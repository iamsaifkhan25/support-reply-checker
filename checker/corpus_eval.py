"""Retrieval benchmark over the labeled Cedarline cases (Milestone 2B).

For each case, the saved reply's text is the query, and its scope (plan, role)
is the query scope. The reply is searched in the case's current release and
in its previous release. Each search is scored against that release's own
labeled evidence (`required_current_evidence` / `required_previous_evidence`).

* An evidence group is satisfied when any ID in it is among the top k hits.
* A release check is fully covered when every required group for that
  release is satisfied. A case is fully covered when all its release checks are.
* `related_current_context` is explanation only and is not scored.

Labels are read only here. They never reach the search index.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .corpus import DEFAULT_CORPUS_DIR, EVALUATION_DIR
from .search import CorpusSearch

SPLITS = ("development", "held_out")


def load_cases(split: str, root: Optional[Path | str] = None) -> list[dict]:
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}. Use one of: {', '.join(SPLITS)}")
    root = Path(root) if root is not None else DEFAULT_CORPUS_DIR
    path = root / EVALUATION_DIR / f"{split}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation split not found. Expected: {path.resolve()}")
    return json.loads(path.read_text(encoding="utf-8"))["cases"]


def _groups(case: dict, key: str) -> list[tuple[str, ...]]:
    seen, out = set(), []
    for claim in case["expected_claims"]:
        for group in claim.get(key, []):
            g = tuple(group)
            if g and g not in seen:
                seen.add(g)
                out.append(g)
    return out


@dataclass
class ReleaseCheck:
    case_id: str
    reply_id: str
    side: str                       # "current" | "previous"
    release: str
    query: str
    plan: Optional[str]
    role: Optional[str]
    groups: list[tuple[str, ...]]
    hit_ids: list[str]
    satisfied: list[bool]

    @property
    def full(self) -> bool:
        return all(self.satisfied)


@dataclass
class MethodReport:
    method: str
    split: str
    k: int
    checks: list[ReleaseCheck] = field(default_factory=list)
    unindexed: list[str] = field(default_factory=list)   # labeled IDs missing from the index

    def group_counts(self, side: Optional[str] = None) -> tuple[int, int]:
        sat = tot = 0
        for c in self.checks:
            if side and c.side != side:
                continue
            sat += sum(c.satisfied)
            tot += len(c.satisfied)
        return sat, tot

    def check_counts(self) -> tuple[int, int]:
        return sum(c.full for c in self.checks), len(self.checks)

    def case_counts(self) -> tuple[int, int]:
        by_case: dict[str, bool] = {}
        for c in self.checks:
            by_case[c.case_id] = by_case.get(c.case_id, True) and c.full
        return sum(by_case.values()), len(by_case)

    def misses(self) -> list[tuple[ReleaseCheck, tuple[str, ...]]]:
        return [(c, g) for c in self.checks for g, ok in zip(c.groups, c.satisfied) if not ok]

    def satisfied_keys(self) -> set[tuple[str, str, tuple[str, ...]]]:
        return {(c.case_id, c.side, g) for c in self.checks for g, ok in zip(c.groups, c.satisfied) if ok}

    def to_dict(self) -> dict:
        gs, gt = self.group_counts()
        cs, ct = self.case_counts()
        return {
            "method": self.method, "split": self.split, "k": self.k,
            "groups": {"satisfied": gs, "total": gt},
            "groups_current": dict(zip(("satisfied", "total"), self.group_counts("current"))),
            "groups_previous": dict(zip(("satisfied", "total"), self.group_counts("previous"))),
            "release_checks_full": dict(zip(("covered", "total"), self.check_counts())),
            "cases_full": {"covered": cs, "total": ct},
            "unindexed_labeled_ids": self.unindexed,
            "checks": [
                {"case_id": c.case_id, "reply_id": c.reply_id, "side": c.side, "release": c.release,
                 "plan": c.plan, "role": c.role, "groups": [list(g) for g in c.groups],
                 "satisfied": c.satisfied, "top_ids": c.hit_ids}
                for c in self.checks
            ],
        }


def run_benchmark(search: CorpusSearch, cases: list[dict], replies: dict[str, dict],
                  method: str, split: str = "", k: int = 5) -> MethodReport:
    report = MethodReport(method=method, split=split, k=k)
    indexed = {p.evidence_id for p in search.corpus.passages}
    missing: set[str] = set()
    for case in cases:
        reply = replies[case["reply_id"]]
        scope = reply.get("scope") or {}
        plan, role = scope.get("plan"), scope.get("role")
        for side, release_key, groups_key in (
            ("current", "current_release", "required_current_evidence"),
            ("previous", "previous_release", "required_previous_evidence"),
        ):
            groups = _groups(case, groups_key)
            if not groups:
                continue
            for g in groups:
                missing.update(i for i in g if i not in indexed)
            release = case[release_key]
            result = search.search(reply["text"], release, method=method, plan=plan, role=role, k=k)
            ids = result.ids
            report.checks.append(ReleaseCheck(
                case_id=case["case_id"], reply_id=case["reply_id"], side=side, release=release,
                query=reply["text"], plan=plan, role=role, groups=groups, hit_ids=ids,
                satisfied=[any(i in ids for i in g) for g in groups],
            ))
    report.unindexed = sorted(missing)
    return report


def _pct(a: int, b: int) -> str:
    return f"{a}/{b} ({100.0 * a / b:.1f}%)" if b else "0/0"


def format_reports(reports: list[MethodReport], unmeasured: dict[str, str], n_cases: int,
                   max_misses: int = 4) -> str:
    lines = []
    split = reports[0].split if reports else ""
    k = reports[0].k if reports else 5
    lines.append(f"Retrieval benchmark: split={split or '?'} ({n_cases} cases), top {k}, query = saved reply text + its plan/role")
    lines.append("")
    header = f"{'method':<10} {'groups (all)':>18} {'current':>16} {'previous':>16} {'full release checks':>21} {'full cases':>16}"
    lines.append(header)
    lines.append("-" * len(header))
    for r in reports:
        lines.append(
            f"{r.method:<10} {_pct(*r.group_counts()):>18} {_pct(*r.group_counts('current')):>16} "
            f"{_pct(*r.group_counts('previous')):>16} {_pct(*r.check_counts()):>21} {_pct(*r.case_counts()):>16}"
        )
    for method, reason in unmeasured.items():
        lines.append(f"{method:<10} unmeasured: {reason.splitlines()[0]}")
    for r in reports:
        if r.unindexed:
            lines.append(f"  [{r.method}] labeled evidence IDs not in the index: {', '.join(r.unindexed)}")
            break

    for r in reports:
        misses = r.misses()
        lines.append("")
        lines.append(f"Misses ({r.method}): {len(misses)} group(s)")
        for c, g in misses[:max_misses]:
            scope = ", ".join(x for x in (c.plan and f"plan={c.plan}", c.role and f"role={c.role}") if x)
            lines.append(f"  {c.case_id} {c.side} {c.release}{' [' + scope + ']' if scope else ''}: \"{c.query}\"")
            lines.append(f"    needed any of: {', '.join(g)}")
            lines.append(f"    top {r.k}: {', '.join(c.hit_ids) or '(none)'}")
        if len(misses) > max_misses:
            lines.append(f"  ... and {len(misses) - max_misses} more (use --out for the full list)")

    if len(reports) > 1:
        lines.append("")
        lines.append("Differences (groups one method satisfies and another misses):")
        any_diff = False
        for a in reports:
            for b in reports:
                if a is b:
                    continue
                only = sorted(a.satisfied_keys() - b.satisfied_keys())
                if only:
                    any_diff = True
                    shown = "; ".join(f"{cid} {side} {'|'.join(g)}" for cid, side, g in only[:3])
                    more = f" (+{len(only) - 3} more)" if len(only) > 3 else ""
                    lines.append(f"  {a.method} only vs {b.method}: {len(only)}: {shown}{more}")
        if not any_diff:
            lines.append("  none")
    return "\n".join(lines)
