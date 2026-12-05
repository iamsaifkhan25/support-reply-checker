"""Score checkers against the labeled cases in tests/cases.json.

Metrics per checker
-------------------
* status matches label  - the checker's status equals the label.
* missed updates        - label is Update needed, checker said something else.
* false confirmations   - checker said Still correct, label says otherwise.
* wrong-version citations shown
                        - a passage shown as current evidence that isn't from
                          the current version (or previous evidence not from
                          the previous version). Should always be 0: the AI
                          checker drops these before they reach the page.
* wrong-version citations attempted (AI only)
                        - the model cited a P passage as current evidence (or
                          the reverse); dropped by citation resolution.
* required citation missing
                        - the label names text the current-version evidence
                          must contain, and no cited current passage has it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from .ai import AIChecker, FakeModel
from .base import STATUS_LABELS, STILL_CORRECT, UPDATE_NEEDED, Article, CheckResult, Reply, ReplyChecker
from .local import LocalChecker

ROOT = Path(__file__).resolve().parent.parent
CASES_FILE = ROOT / "tests" / "cases.json"
FAKE_RESPONSES_FILE = ROOT / "tests" / "fake_model_responses.json"


def load_cases(path: Path = CASES_FILE) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["cases"]


def load_fake_responses(path: Path = FAKE_RESPONSES_FILE) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    data.pop("_about", None)
    return data


def run_case(checker: ReplyChecker, case: dict) -> dict[str, CheckResult]:
    results = checker.check(
        Article(**case["previous"]),
        Article(**case["current"]),
        [Reply(**r) for r in case["replies"]],
    )
    return {r.reply_id: r for r in results}


def evidence(result: CheckResult) -> tuple[list[dict], list[dict]]:
    """All passages a result shows as current / previous evidence."""
    claims = (result.details or {}).get("claims")
    if claims:
        cur = [p for c in claims for p in c["current"]]
        prev = [p for c in claims for p in c["previous"]]
        return cur, prev
    cur = [{"version": result.current_passage.version, "text": result.current_passage.text}] if result.current_passage else []
    prev = [{"version": result.previous_passage.version, "text": result.previous_passage.text}] if result.previous_passage else []
    return cur, prev


@dataclass
class ReplyScore:
    case_id: str
    reply_id: str
    reply_text: str
    label: str
    status: str
    missed_update: bool
    false_confirmation: bool
    wrong_version_shown: int
    wrong_version_attempted: int
    missing_citation: bool
    error: Optional[str] = None
    result: Optional[CheckResult] = None

    @property
    def correct(self) -> bool:
        return self.status == self.label and not self.error


def score_reply(case: dict, reply: dict, result: CheckResult) -> ReplyScore:
    label = case["labels"][reply["id"]]
    previous, current = case["previous"], case["current"]
    cur, prev = evidence(result)
    shown = sum(1 for p in cur if p["version"] != current["version"] or p["text"] not in " ".join(current["text"].split()))
    shown += sum(1 for p in prev if p["version"] != previous["version"] or p["text"] not in " ".join(previous["text"].split()))
    issues = (result.details or {}).get("citation_issues", [])
    attempted = sum(1 for i in issues if i["problem"] == "wrong_version")
    need = label.get("must_cite_current")
    missing = bool(need) and not any(need in p["text"] for p in cur if p["version"] == current["version"])
    return ReplyScore(
        case_id=case["id"],
        reply_id=reply["id"],
        reply_text=reply["text"],
        label=label["status"],
        status=result.status,
        missed_update=label["status"] == UPDATE_NEEDED and result.status != UPDATE_NEEDED,
        false_confirmation=result.status == STILL_CORRECT and label["status"] != STILL_CORRECT,
        wrong_version_shown=shown,
        wrong_version_attempted=attempted,
        missing_citation=missing,
        error=(result.details or {}).get("error"),
        result=result,
    )


@dataclass
class Report:
    name: str
    scores: list[ReplyScore] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.scores)

    def count(self, attr: str) -> int:
        return sum(int(getattr(s, attr)) for s in self.scores)

    @property
    def updates_labeled(self) -> int:
        return sum(1 for s in self.scores if s.label == UPDATE_NEEDED)

    def metrics(self) -> dict:
        return {
            "replies": self.total,
            "correct": self.count("correct"),
            "missed_updates": self.count("missed_update"),
            "updates_labeled": self.updates_labeled,
            "false_confirmations": self.count("false_confirmation"),
            "wrong_version_shown": self.count("wrong_version_shown"),
            "wrong_version_attempted": self.count("wrong_version_attempted"),
            "missing_citations": self.count("missing_citation"),
            "errors": sum(1 for s in self.scores if s.error),
        }


def evaluate(name: str, make_checker: Callable[[dict], ReplyChecker], cases: list[dict]) -> Report:
    report = Report(name)
    for case in cases:
        results = run_case(make_checker(case), case)
        for reply in case["replies"]:
            report.scores.append(score_reply(case, reply, results[reply["id"]]))
    return report


def local_factory(case: dict) -> ReplyChecker:
    return LocalChecker()


def fake_ai_factory(fake_responses: dict, top_k: int = 4) -> Callable[[dict], ReplyChecker]:
    def make(case: dict) -> ReplyChecker:
        return AIChecker(FakeModel(fake_responses.get(case["id"], {})), top_k=top_k, max_workers=1)
    return make


# ---------------------------------------------------------------------------
# Text report
# ---------------------------------------------------------------------------


def _label(status: str) -> str:
    return STATUS_LABELS.get(status, status)


def format_table(reports: list[Report]) -> str:
    rows = [
        ("Status matches label", lambda m: f"{m['correct']}/{m['replies']}"),
        ("Missed updates", lambda m: f"{m['missed_updates']} of {m['updates_labeled']}"),
        ("False confirmations", lambda m: str(m["false_confirmations"])),
        ("Wrong-version citations shown", lambda m: str(m["wrong_version_shown"])),
        ("  model attempts (dropped)", lambda m: str(m["wrong_version_attempted"])),
        ("Required citation missing", lambda m: str(m["missing_citations"])),
        ("Checks that failed to run", lambda m: str(m["errors"])),
    ]
    metrics = [r.metrics() for r in reports]
    width0 = max(len(r[0]) for r in rows) + 2
    widths = [max(len(r.name), 8) + 3 for r in reports]
    lines = [" " * width0 + "".join(r.name.rjust(w) for r, w in zip(reports, widths))]
    for title, fmt in rows:
        lines.append(title.ljust(width0) + "".join(fmt(m).rjust(w) for m, w in zip(metrics, widths)))
    return "\n".join(lines)


def format_findings(reports: list[Report]) -> str:
    sections = [
        ("Missed updates (label: Update needed)", lambda s: s.missed_update),
        ("False confirmations (said Still correct, label differs)", lambda s: s.false_confirmation),
        ("Wrong-version citations", lambda s: s.wrong_version_shown or s.wrong_version_attempted),
        ("Required citation missing", lambda s: s.missing_citation),
        ("Other differences from the label", lambda s: not s.correct and not s.missed_update and not s.false_confirmation),
        ("Checks that failed to run", lambda s: bool(s.error)),
    ]
    out = []
    for title, pick in sections:
        hits = [(r.name, s) for r in reports for s in r.scores if pick(s)]
        out.append(f"{title}: {'none' if not hits else ''}".rstrip())
        for name, s in hits:
            extra = f" [{s.error}]" if s.error else ""
            out.append(
                f"  {name}: {s.case_id}/{s.reply_id} -> {_label(s.status)} (label: {_label(s.label)}){extra}\n"
                f"      “{s.reply_text}”"
            )
    return "\n".join(out)
