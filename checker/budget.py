"""Cost estimates and a persisted spend ledger for paid model calls (Milestone 3A).

Estimate (an upper bound, never an average)
-------------------------------------------
* Input tokens: the UTF-8 byte count of everything sent (instructions,
  prompt and the JSON schema) plus a fixed allowance for message framing.
  A byte-level tokenizer never produces more tokens than bytes, so this
  bounds the billed input tokens (usually 3-4x too high for English text).
* Output tokens: the request's `max_output_tokens`, which also caps
  reasoning tokens. The provider cannot bill more output than that.
* Cost: both bounds times the model's list price, with cached input billed
  at the full input price.

Ledger
------
A JSON file (default `runs/spend-ledger.json`, ignored by Git) that keeps
every paid request across runs. Before a request, the caller reserves its
estimated maximum. The reservation is written to disk *before* the request
is sent, so a crash still counts it. After the call:

* usage returned  -> the entry is reconciled to the actual cost of that usage;
* usage unknown   -> the reservation is kept as the entry's cost.

Committed spend = reconciled costs + reservations still open or unknown.
A request is refused (BudgetExceeded) if committed spend plus its
reservation would exceed the cap, so it is never sent.
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

DEFAULT_LEDGER = Path(__file__).resolve().parent.parent / "runs" / "spend-ledger.json"
FRAMING_TOKENS = 256  # allowance for message/role framing and structured-output overhead


@dataclass(frozen=True)
class Price:
    input_per_mtok: float     # USD per 1M input tokens
    output_per_mtok: float    # USD per 1M output tokens (reasoning tokens included)
    source: str
    cached_input_per_mtok: Optional[float] = None  # None: use full input rate (e.g. CLI override)

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return input_tokens * self.input_per_mtok / 1e6 + output_tokens * self.output_per_mtok / 1e6


# Standard text-token rates, checked against the official model page on 2026-12-06.
GPT6_LUNA_PRICING_URL = "https://developers.openai.com/api/docs/models/gpt-6-luna"
PRICES: dict[str, Price] = {
    "gpt-6-luna": Price(0.10, 0.50, f"OpenAI GPT-6 Luna model page, checked 2026-12-06: {GPT6_LUNA_PRICING_URL}",
                        cached_input_per_mtok=0.01),
}


def price_for(model: str, input_per_mtok: Optional[float] = None,
              output_per_mtok: Optional[float] = None) -> Optional[Price]:
    """Overrides win; otherwise the table entry for the model (or its dated snapshot)."""
    if input_per_mtok is not None and output_per_mtok is not None:
        return Price(input_per_mtok, output_per_mtok, "command-line override")
    for name, price in PRICES.items():
        if model == name or model.startswith(name + "-"):
            return price
    return None


def input_token_bound(*parts: str) -> int:
    return sum(len(p.encode("utf-8")) for p in parts) + FRAMING_TOKENS


def usage_cost(price: Price, usage: dict) -> float:
    inputs = int(usage.get("input_tokens", 0))
    cached = min(inputs, max(0, int(usage.get("cached_input_tokens", 0))))
    cached_rate = price.cached_input_per_mtok if price.cached_input_per_mtok is not None else price.input_per_mtok
    # Reasoning tokens are already included in output_tokens; do not bill them twice.
    return price.cost(inputs - cached, int(usage.get("output_tokens", 0))) + cached * cached_rate / 1e6


class BudgetExceeded(Exception):
    pass


class LedgerError(Exception):
    """The ledger file can't be read, so committed spend is unknown."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class SpendLedger:
    RESERVED = "reserved"        # request about to be sent / in flight
    RECONCILED = "reconciled"    # usage returned, cost = actual
    UNKNOWN = "usage_unknown"    # call ended without usage: reservation kept

    def __init__(self, path: Path | str = DEFAULT_LEDGER):
        self.path = Path(path)
        self.entries: list[dict] = []
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                self.entries = list(data["entries"])
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise LedgerError(f"Spend ledger {self.path} is unreadable ({exc}). "
                                  "Fix or move it; committed spend is unknown.") from exc

    @staticmethod
    def entry_cost(e: dict) -> float:
        return float(e["actual_usd"]) if e["status"] == SpendLedger.RECONCILED else float(e["reserved_usd"])

    def committed_usd(self) -> float:
        return sum(self.entry_cost(e) for e in self.entries)

    def remaining_usd(self, budget_usd: float) -> float:
        return budget_usd - self.committed_usd()

    def check(self, amount_usd: float, budget_usd: float) -> None:
        committed = self.committed_usd()
        if committed + amount_usd > budget_usd + 1e-12:
            raise BudgetExceeded(
                f"would exceed the ${budget_usd:.4f} cap: ${committed:.6f} already committed "
                f"+ ${amount_usd:.6f} reserved for this request = ${committed + amount_usd:.6f}"
            )

    def reserve(self, *, run_id: str, case_id: str, model: str, amount_usd: float, budget_usd: float,
                input_token_bound: int, max_output_tokens: int) -> str:
        self.check(amount_usd, budget_usd)
        entry_id = uuid.uuid4().hex[:12]
        self.entries.append({
            "id": entry_id, "run_id": run_id, "case_id": case_id, "model": model,
            "status": self.RESERVED, "reserved_usd": round(amount_usd, 8), "actual_usd": None,
            "input_token_bound": input_token_bound, "max_output_tokens": max_output_tokens,
            "usage": None, "created": _now(), "updated": _now(), "note": "",
        })
        self.save()  # on disk before the request goes out
        return entry_id

    def _get(self, entry_id: str) -> dict:
        for e in self.entries:
            if e["id"] == entry_id:
                return e
        raise KeyError(entry_id)

    def reconcile(self, entry_id: str, usage: dict, actual_usd: float, note: str = "") -> None:
        e = self._get(entry_id)
        e.update(status=self.RECONCILED, actual_usd=round(actual_usd, 8), usage=usage, updated=_now(), note=note)
        self.save()

    def mark_unknown(self, entry_id: str, note: str) -> None:
        e = self._get(entry_id)
        e.update(status=self.UNKNOWN, updated=_now(), note=note)
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps({"version": 1, "entries": self.entries}, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)
