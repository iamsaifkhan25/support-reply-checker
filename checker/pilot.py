"""Budgeted pilot runner for the corpus verifier (Milestone 3A).

`prepare()` does everything that is free: retrieval, prompt, and the
conservative cost bound for each case. `run_live()` then sends at most one
request per case, one at a time:

    check cap -> reserve (written to disk) -> one call -> reconcile or keep reservation -> decide

It stops before any request whose reservation would push committed spend
(across all runs in the ledger) over the cap. Cases after the stop are
recorded as not run, and no request is sent for them.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from .ai import ModelClient, ModelError, ModelRequest
from .budget import BudgetExceeded, Price, SpendLedger, input_token_bound, usage_cost
from .corpus import Corpus
from .corpus_verify import (
    CaseInput, Evidence, decide, decision_dict, failed, make_request, parse_output, prompt_hash, retrieve_evidence,
)
from .search import CorpusSearch

DEFAULT_MAX_OUTPUT_TOKENS = 4000
DEFAULT_MAX_INPUT_TOKENS = 16000


def run_cost_summary(records: list[dict], budget_usd: Optional[float], ledger_committed_usd: float) -> dict:
    """Run totals come only from its records; remaining budget uses the whole ledger.

    Older saved runs lack request_sent. A latency or settled/reserved cost is
    evidence of a call in those records, including failed calls without usage.
    """
    sent = [r for r in records if r.get("request_sent", r.get("latency_s") is not None
                                      or r.get("ledger_cost_usd") is not None)]
    pending = [r for r in sent if r.get("actual_usd") is None]
    return {
        "calls_sent": len(sent),
        "usage_cost_usd": round(sum(r["actual_usd"] for r in sent if r.get("actual_usd") is not None), 8),
        "pending_reservations": len(pending),
        "pending_reservations_usd": round(sum(r.get("ledger_cost_usd") or r["estimated_max_usd"]
                                               for r in pending), 8),
        "budget_usd": budget_usd,
        "ledger_committed_usd": round(ledger_committed_usd, 8),
        "remaining_ledger_budget_usd": (round(budget_usd - ledger_committed_usd, 8)
                                        if budget_usd is not None else None),
    }


def format_run_cost(summary: dict, historical: bool = False) -> str:
    suffix = " (historical)" if historical else ""
    remaining = summary["remaining_ledger_budget_usd"]
    return "\n".join([
        "Run cost summary" + suffix + ":",
        f"  Calls sent{suffix}: {summary['calls_sent']}",
        f"  Cost calculated from returned usage{suffix}: ${summary['usage_cost_usd']:.8f}",
        f"  Pending reservations{suffix}: {summary['pending_reservations']} "
        f"(${summary['pending_reservations_usd']:.8f}; usage unknown)",
        "  Remaining ledger budget" + (" (at save time)" if historical else "") + ": "
        + (f"${remaining:.8f}" if remaining is not None else "unknown (no saved budget cap)"),
    ])


@dataclass
class Prepared:
    case: CaseInput
    evidence: Evidence
    request: ModelRequest
    prompt_sha256: str
    input_token_bound: int
    max_output_tokens: int
    reserve_usd: float
    too_large: bool


def prepare(cases: list[CaseInput], search: CorpusSearch, corpus: Corpus, method: str, k: int, price: Price,
            max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
            max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS) -> list[Prepared]:
    out = []
    for case in cases:
        evidence = retrieve_evidence(search, case, method=method, k=k)
        request = make_request(case, evidence, corpus, max_output_tokens=max_output_tokens)
        bound = input_token_bound(request.system, request.prompt, json.dumps(request.schema))
        out.append(Prepared(case, evidence, request, prompt_hash(request), bound, max_output_tokens,
                            price.cost(bound, max_output_tokens), bound > max_input_tokens))
    return out


def _base_record(p: Prepared, model: str, run_id: str) -> dict:
    return {
        "run_id": run_id, "case_id": p.case.case_id, "reply_id": p.case.reply_id, "reply_text": p.case.text,
        "scope": {"plan": p.case.plan, "role": p.case.role},
        "releases": {"previous": p.case.previous_release, "current": p.case.current_release},
        "retrieval": {
            "method": p.evidence.method, "embedder": p.evidence.embedder,
            "previous": [{"evidence_id": x.evidence_id, "location": x.location} for x in p.evidence.previous],
            "current": [{"evidence_id": x.evidence_id, "location": x.location} for x in p.evidence.current],
        },
        "model": model, "prompt_sha256": p.prompt_sha256, "evidence_revision": p.evidence.revision(),
        "input_token_bound": p.input_token_bound, "max_output_tokens": p.max_output_tokens,
        "estimated_max_usd": round(p.reserve_usd, 8),
        "status": None, "label": None, "explanation": None, "citations": [], "claims": [], "issues": [],
        "draft": None, "draft_withheld": False, "served_by": None, "usage": None, "actual_usd": None,
        "ledger_cost_usd": None, "latency_s": None, "error": None, "raw_output": None, "not_run_reason": None,
        "request_sent": False,
    }


def run_live(prepared: list[Prepared], provider: ModelClient, ledger: SpendLedger, budget_usd: float, price: Price,
             corpus_ids: set[str], run_id: Optional[str] = None, out_path: Optional[Path] = None,
             log: Callable[[str], None] = print, clock: Callable[[], float] = time.perf_counter) -> list[dict]:
    run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    records: list[dict] = []
    stopped: Optional[str] = None

    def save():
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps({
                "run_id": run_id, "model": provider.name, "budget_usd": budget_usd,
                "price": {"input_per_mtok": price.input_per_mtok, "output_per_mtok": price.output_per_mtok,
                          "cached_input_per_mtok": price.cached_input_per_mtok, "source": price.source},
                "ledger": str(ledger.path), "ledger_committed_usd": round(ledger.committed_usd(), 8),
                "run_cost_summary": run_cost_summary(records, budget_usd, ledger.committed_usd()),
                "stopped": stopped, "records": records,
            }, indent=2, ensure_ascii=False), encoding="utf-8")

    for p in prepared:
        rec = _base_record(p, provider.name, run_id)
        records.append(rec)
        if stopped:
            rec["not_run_reason"] = f"not sent: {stopped}"
            continue
        if p.too_large:
            rec["not_run_reason"] = f"not sent: input bound {p.input_token_bound} tokens exceeds the input limit"
            continue
        try:
            entry = ledger.reserve(run_id=run_id, case_id=p.case.case_id, model=provider.name,
                                   amount_usd=p.reserve_usd, budget_usd=budget_usd,
                                   input_token_bound=p.input_token_bound, max_output_tokens=p.max_output_tokens)
        except BudgetExceeded as exc:
            stopped = f"stopped before {p.case.case_id}: {exc}"
            rec["not_run_reason"] = f"not sent: {exc}"
            log(f"  {p.case.case_id}: STOP, {exc}. No request sent.")
            continue

        t0 = clock()
        usage, response, error = None, None, None
        rec["request_sent"] = True
        try:
            response = provider.complete(p.request)
            usage = response.usage
        except ModelError as exc:
            error, usage = str(exc), exc.usage
        except Exception as exc:  # never let one case end the run silently
            error = f"{type(exc).__name__}: {exc}"
        rec["latency_s"] = round(clock() - t0, 3)

        if usage is not None:
            actual = usage_cost(price, usage)
            ledger.reconcile(entry, usage, actual)
            rec.update(usage=usage, actual_usd=round(actual, 8), ledger_cost_usd=round(actual, 8))
        else:
            ledger.mark_unknown(entry, error or "provider returned no usage")
            rec["ledger_cost_usd"] = round(p.reserve_usd, 8)

        if response is not None:
            rec["served_by"] = response.served_by
            rec["raw_output"] = response.data
            try:
                decision = decide(p.case, p.evidence, parse_output(response.data), corpus_ids)
            except ValueError as exc:
                error = str(exc)
                decision = failed(error)
        else:
            decision = failed(error or "no response")
        rec["error"] = error
        rec.update({k: v for k, v in decision_dict(decision).items()
                    if k in ("status", "label", "explanation", "citations", "claims", "issues", "draft",
                             "draft_withheld")})
        cost = rec["actual_usd"] if rec["actual_usd"] is not None else rec["ledger_cost_usd"]
        log(f"  {p.case.case_id}: {decision.label:<14} ${cost:.6f}{'' if usage else ' (reserved, usage unknown)'} "
            f"{rec['latency_s']:.1f}s{'  error: ' + error if error else ''}")
        save()
    save()
    return records
