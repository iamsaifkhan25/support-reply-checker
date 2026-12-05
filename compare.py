"""Compare the Local check and the AI check on the labeled cases.

    python compare.py                 # Local check vs AI check with recorded (fake) model responses
    python compare.py --live          # also run the real model; reported in its own section
    python compare.py --live --model claude-sonnet-5-5 --effort medium

Reports missed updates, false confirmations and wrong-version citations for
each checker. The default run makes no network calls. A live run calls the
Anthropic API once per labeled reply (billed) and saves every result to
runs/live-<time>.json so you can see exactly what the model returned.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from checker.ai import AIChecker, AIConfig
from checker.evaluate import (
    CASES_FILE,
    FAKE_RESPONSES_FILE,
    evaluate,
    fake_ai_factory,
    format_findings,
    format_table,
    load_cases,
    load_fake_responses,
    local_factory,
)

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "runs"


def _configure_stdout() -> None:
    # Arrows and quotes in the report: make sure a Windows console doesn't choke on them.
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass


def main(argv: list[str] | None = None) -> int:
    _configure_stdout()
    parser = argparse.ArgumentParser(description="Compare Local check and AI check on the labeled cases.")
    parser.add_argument("--cases", default=str(CASES_FILE), help="labeled cases file")
    parser.add_argument("--fake-responses", default=str(FAKE_RESPONSES_FILE), help="recorded model responses")
    parser.add_argument("--live", action="store_true", help="also run the configured model for real (billed)")
    parser.add_argument("--model", help="model for --live (default: CHECKER_MODEL or claude-opus-5-5)")
    parser.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"], help="effort for --live")
    args = parser.parse_args(argv)

    cases = load_cases(Path(args.cases))
    fake = load_fake_responses(Path(args.fake_responses))
    n_replies = sum(len(c["replies"]) for c in cases)

    local = evaluate("Local check", local_factory, cases)
    ai_fake = evaluate("AI check (fake model)", fake_ai_factory(fake), cases)

    print(f"Labeled cases: {len(cases)} cases, {n_replies} replies ({Path(args.cases).name})")
    print()
    print(format_table([local, ai_fake]))
    print()
    print(format_findings([local, ai_fake]))
    print()
    print(
        "Note: “AI check (fake model)” replays hand-written responses from "
        f"{Path(args.fake_responses).name}. It verifies retrieval, citation resolution and the "
        "status rules, not a real model's judgement. Use --live for that."
    )

    if not args.live:
        return 0

    print()
    print("=" * 72)
    config = AIConfig.from_env()
    config.enabled = True
    if args.model:
        config.model = args.model
    if args.effort:
        config.effort = args.effort
    print(f"LIVE MODEL RUN: {config.model} (effort {config.effort}, top_k {config.top_k})")
    print("=" * 72)
    reason = config.unavailable_reason()
    if reason:
        print(f"Skipped: {reason}")
        return 1

    model = config.make_model()
    live = evaluate(f"AI check ({config.model})", lambda case: AIChecker(model, top_k=config.top_k), cases)
    errors = live.metrics()["errors"]
    if errors == live.total:
        first = next(s.error for s in live.scores if s.error)
        print(f"Every call failed, so nothing was verified. First error: {first}")
        return 1
    if errors:
        print(f"WARNING: {errors} of {live.total} checks failed to run; their rows below verify nothing.")
    print(format_table([live]))
    print()
    print(format_findings([live]))
    print()
    served = sorted({(s.result.details or {}).get("served_by") for s in live.scores if s.result and (s.result.details or {}).get("served_by")})
    print(f"Answered by: {', '.join(served) if served else 'no model answered'}")
    print()
    print("Per reply:")
    for s in live.scores:
        mark = "ok " if s.correct else "XX "
        print(f"  {mark}{s.case_id}/{s.reply_id}: {s.result.label} (label: {s.label.replace('_', ' ')})")
        print(f"      {s.result.explanation}")

    RUNS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = RUNS_DIR / f"live-{stamp}.json"
    path.write_text(json.dumps({
        "model": config.model,
        "effort": config.effort,
        "top_k": config.top_k,
        "metrics": live.metrics(),
        "results": [
            {"case": s.case_id, "reply": s.reply_id, "label": s.label, **s.result.to_dict()}
            for s in live.scores
        ],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print()
    print(f"Saved every live result to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
