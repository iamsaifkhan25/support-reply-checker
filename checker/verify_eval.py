"""Scores verifier results against the evaluation labels (Milestone 3A).

This is the only Milestone 3A module that reads labels (expected status,
expected verdicts, required evidence, example corrections). The verifier
itself never sees them.

Per case:
* status match (expected_status vs the verifier's status);
* false confirmation: Still correct when the label isn't;
* missed update: label Update needed, verifier said Still correct;
* current evidence: each required current-evidence group is satisfied when
  a verified citation (supports/contradicts/context) names one of its IDs;
* wrong-release citations the code rejected.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from .base import STILL_CORRECT, UPDATE_NEEDED
from .corpus_eval import load_cases


def _groups(case: dict, key: str) -> list[tuple[str, ...]]:
    out = []
    for claim in case["expected_claims"]:
        for g in claim.get(key, []):
            if tuple(g) not in out:
                out.append(tuple(g))
    return out


def score(records: list[dict], split: str = "development", root: Optional[Path | str] = None) -> dict:
    labels = {c["case_id"]: c for c in load_cases(split, root)}
    rows = []
    for r in records:
        if r.get("status") is None:  # not run (budget stop)
            rows.append({"case_id": r["case_id"], "ran": False})
            continue
        case = labels[r["case_id"]]
        cited = {c["evidence_id"] for c in r.get("citations", []) if c["stance"] != "previous"}
        groups = _groups(case, "required_current_evidence")
        wrong_release = sum(1 for cl in r.get("claims", []) for c in cl["citations"] if c.get("problem") == "wrong_release")
        rows.append({
            "case_id": r["case_id"], "ran": True,
            "expected": case["expected_status"], "got": r["status"],
            "match": case["expected_status"] == r["status"],
            "false_confirmation": r["status"] == STILL_CORRECT and case["expected_status"] != STILL_CORRECT,
            "missed_update": case["expected_status"] == UPDATE_NEEDED and r["status"] == STILL_CORRECT,
            "evidence_groups": [sum(any(i in cited for i in g) for g in groups), len(groups)],
            "wrong_release_citations": wrong_release,
            "has_example_correction": bool(case.get("example_corrected_reply")),
        })
    ran = [x for x in rows if x["ran"]]
    return {
        "cases": rows,
        "ran": len(ran),
        "status_match": sum(x["match"] for x in ran),
        "false_confirmations": sum(x["false_confirmation"] for x in ran),
        "missed_updates": sum(x["missed_update"] for x in ran),
        "evidence_groups": [sum(x["evidence_groups"][0] for x in ran), sum(x["evidence_groups"][1] for x in ran)],
        "wrong_release_citations": sum(x["wrong_release_citations"] for x in ran),
    }


def format_score(s: dict) -> str:
    lines = ["Score against development labels (scorer only; labels never reach the model):",
             f"{'case':<10} {'expected':<14} {'got':<14} {'match':<6} {'current evidence':<17} wrong-release"]
    for x in s["cases"]:
        if not x["ran"]:
            lines.append(f"{x['case_id']:<10} not run")
            continue
        g = x["evidence_groups"]
        lines.append(f"{x['case_id']:<10} {x['expected']:<14} {x['got']:<14} {'yes' if x['match'] else 'NO':<6} "
                     f"{g[0]}/{g[1]:<15} {x['wrong_release_citations']}")
    eg = s["evidence_groups"]
    lines.append(f"Status match {s['status_match']}/{s['ran']} | false confirmations {s['false_confirmations']} | "
                 f"missed updates {s['missed_updates']} | current evidence groups cited {eg[0]}/{eg[1]} | "
                 f"wrong-release citations rejected {s['wrong_release_citations']}")
    return "\n".join(lines)
