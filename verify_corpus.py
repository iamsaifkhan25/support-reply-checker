"""Milestone 3A: verify saved Cedarline replies with retrieved evidence and one OpenAI model.

    python verify_corpus.py --estimate                      # offline: cases, model, upper cost bound
    python verify_corpus.py --live --budget-usd 0.50        # paid: at most one request per reply
    python verify_corpus.py --score runs/verify-<id>.json   # offline: re-score a saved run

--estimate never sends anything. --live reads OPENAI_API_KEY from the
environment, sends replies one at a time with no retries and no model
fallback, and stops before any request whose reserved maximum would push the
spend ledger (runs/spend-ledger.json, shared by all runs) over the cap.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from checker.ai import DEFAULT_OPENAI_MODEL, OpenAIModel
from checker.budget import DEFAULT_LEDGER, LedgerError, SpendLedger, price_for
from checker.corpus import DEFAULT_CORPUS_DIR, CorpusNotFound, load_corpus
from checker.corpus_verify import DEFAULT_METHOD, DEFAULT_TOP_K, PILOT_REPLY_IDS, load_case_inputs
from checker.pilot import (
    DEFAULT_MAX_INPUT_TOKENS, DEFAULT_MAX_OUTPUT_TOKENS, format_run_cost, prepare, run_cost_summary, run_live,
)
from checker.search import (
    DEFAULT_CACHE_DIR, METHODS, CorpusSearch, EmbedderUnavailable, EmbeddingCache, SentenceTransformerEmbedder,
)
from checker.verify_eval import format_score, score

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


def _utf8_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Verify saved Cedarline replies against retrieved release evidence.")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--estimate", action="store_true", help="offline: show cases, model and upper cost bound")
    mode.add_argument("--live", action="store_true", help="paid: call the model once per reply, within --budget-usd")
    mode.add_argument("--score", metavar="RUN_JSON", help="offline: score a saved run against the labels")
    ap.add_argument("--budget-usd", type=float, help="spend cap for the whole ledger (required with --live)")
    ap.add_argument("--model", default=os.environ.get("CHECKER_OPENAI_MODEL") or DEFAULT_OPENAI_MODEL)
    ap.add_argument("--cases", default=",".join(PILOT_REPLY_IDS), help="reply IDs (development split)")
    ap.add_argument("--method", choices=METHODS, default=DEFAULT_METHOD, help="retrieval method (default semantic)")
    ap.add_argument("--top", type=int, default=DEFAULT_TOP_K, help="passages per release (default 5)")
    ap.add_argument("--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS)
    ap.add_argument("--max-input-tokens", type=int, default=DEFAULT_MAX_INPUT_TOKENS,
                    help="refuse a request whose input bound exceeds this")
    ap.add_argument("--reasoning-effort", choices=("minimal", "low", "medium", "high"), default=None,
                    help="sent only if set")
    ap.add_argument("--price-input-per-mtok", type=float, help="override the input price (USD per 1M tokens)")
    ap.add_argument("--price-output-per-mtok", type=float, help="override the output price (USD per 1M tokens)")
    ap.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    ap.add_argument("--out", help="run file (default runs/verify-<run id>.json)")
    ap.add_argument("--corpus", default=str(DEFAULT_CORPUS_DIR))
    ap.add_argument("--timeout", type=float, default=120.0, help="seconds per request")
    return ap


def _search(args, corpus) -> CorpusSearch:
    embedder = SentenceTransformerEmbedder() if args.method != "keyword" else None
    return CorpusSearch(corpus, embedder=embedder, cache=EmbeddingCache(DEFAULT_CACHE_DIR))


def _print_estimate(args, prepared, price, ledger, corpus) -> float:
    total = sum(p.reserve_usd for p in prepared if not p.too_large)
    print(f"Model: {args.model}   (no retries, no model fallback, structured output, store=false)")
    print(f"Price: ${price.input_per_mtok:.4f} input / ${price.output_per_mtok:.4f} output per 1M tokens "
          f"({price.source})")
    emb = prepared[0].evidence.embedder if prepared else None
    print(f"Retrieval: {args.method}{' (' + emb + ', local CPU)' if emb else ''}, top {args.top} per release, "
          f"{len(corpus.passages)}/{corpus.listed_passages} corpus passages indexed")
    print(f"Upper bound per request: input <= UTF-8 bytes of instructions+prompt+schema + 256; "
          f"output <= max_output_tokens ({args.max_output_tokens})")
    print()
    print(f"{'case':<10} {'reply':<6} {'releases':<13} {'plan':<6} {'role':<16} {'in<=':>6} {'out<=':>6} {'max USD':>10}")
    for p in prepared:
        c = p.case
        flag = "  TOO LARGE: will not be sent" if p.too_large else ""
        print(f"{c.case_id:<10} {c.reply_id:<6} {c.previous_release + '->' + c.current_release:<13} "
              f"{c.plan or '-':<6} {c.role or '-':<16} {p.input_token_bound:>6} {p.max_output_tokens:>6} "
              f"{p.reserve_usd:>10.6f}{flag}")
    print(f"{'':<10} {'':<6} {'':<13} {'':<6} {'':<16} {'':>6} {'':>6} {'----------':>10}")
    print(f"Conservative upper estimate for {sum(not p.too_large for p in prepared)} request(s): ${total:.6f}")
    committed = ledger.committed_usd()
    print(f"Spend ledger {ledger.path}: ${committed:.6f} committed over {len(ledger.entries)} earlier request(s)")
    if args.budget_usd is not None:
        left = args.budget_usd - committed
        verdict = "fits" if total <= left + 1e-12 else "does NOT fit (the run would stop early)"
        print(f"Cap ${args.budget_usd:.2f}: ${left:.6f} left; this run {verdict}")
    return total


def main(argv=None) -> int:
    _utf8_stdout()
    args = build_parser().parse_args(argv)

    if args.score:
        data = json.loads(Path(args.score).read_text(encoding="utf-8"))
        print(format_score(score(data["records"], root=args.corpus)))
        print()
        print(format_run_cost(run_cost_summary(data["records"], data.get("budget_usd"),
                                               data.get("ledger_committed_usd", 0)), historical=True))
        print("New API spend for this command: $0.00 (offline scoring; no calls sent)")
        return 0

    if args.live and args.budget_usd is None:
        print("--live needs an explicit --budget-usd (for example --budget-usd 0.50).", file=sys.stderr)
        return 2
    if args.budget_usd is not None and args.budget_usd <= 0:
        print("--budget-usd must be positive.", file=sys.stderr)
        return 2
    price = price_for(args.model, args.price_input_per_mtok, args.price_output_per_mtok)
    if price is None:
        print(f"No price known for {args.model}. Pass --price-input-per-mtok and --price-output-per-mtok.",
              file=sys.stderr)
        return 2
    try:
        ledger = SpendLedger(args.ledger)
    except LedgerError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    try:
        corpus = load_corpus(args.corpus)
        cases = load_case_inputs([c.strip() for c in args.cases.split(",") if c.strip()], root=args.corpus)
    except (CorpusNotFound, KeyError) as exc:
        print(str(exc).strip("'\""), file=sys.stderr)
        return 2
    for prob in corpus.problems:
        print(f"SOURCE PROBLEM {prob.path}: {prob.reason}", file=sys.stderr)
    try:
        prepared = prepare(cases, _search(args, corpus), corpus, args.method, args.top, price,
                           args.max_output_tokens, args.max_input_tokens)
    except EmbedderUnavailable as exc:
        print(f"{args.method} retrieval is unavailable: {exc}\nOr run with --method keyword.", file=sys.stderr)
        return 3

    print("LIVE RUN" if args.live else "ESTIMATE ONLY: no API request is sent.")
    _print_estimate(args, prepared, price, ledger, corpus)
    if not args.live:
        print(format_run_cost(run_cost_summary([], args.budget_usd, ledger.committed_usd())))
        print("API spend for this command: $0.00")
        return 0

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        print("OPENAI_API_KEY is not set in this environment. Nothing was sent.", file=sys.stderr)
        return 2
    provider = OpenAIModel(args.model, api_key=api_key, max_output_tokens=args.max_output_tokens,
                           reasoning_effort=args.reasoning_effort, timeout=args.timeout)
    from datetime import datetime, timezone
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(args.out) if args.out else ROOT / "runs" / f"verify-{run_id}.json"
    print()
    print(f"Sending sequentially (run {run_id}):")
    records = run_live(prepared, provider, ledger, args.budget_usd, price,
                       {p.evidence_id for p in corpus.passages}, run_id=run_id, out_path=out)
    print()
    for r in records:
        if r["status"] is None:
            print(f"{r['case_id']}: {r['not_run_reason']}")
            continue
        print(f"{r['case_id']} [{r['reply_id']}] {r['label']}: {r['explanation']}")
        for c in r["citations"]:
            print(f"    {c['stance']:<11} {c['evidence_id']} ({c['location']}): “{c['quote']}”")
        if r["draft"]:
            print(f"    Draft: {r['draft']}")
    print()
    summary = run_cost_summary(records, args.budget_usd, ledger.committed_usd())
    print(format_run_cost(summary))
    print(f"Saved {out}")
    print()
    print(format_score(score(records, root=args.corpus)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
