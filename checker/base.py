"""Shared types for reply checkers.

Every checker (the local rule-based one and the AI one) takes the same inputs and returns the same CheckResult objects, so the
server and the page never need to know which checker produced a result.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

UPDATE_NEEDED = "update_needed"
STILL_CORRECT = "still_correct"
NEEDS_REVIEW = "needs_review"

STATUS_LABELS = {
    UPDATE_NEEDED: "Update needed",
    STILL_CORRECT: "Still correct",
    NEEDS_REVIEW: "Needs review",
}


@dataclass
class Article:
    version: str
    text: str


@dataclass
class Reply:
    id: str
    text: str


@dataclass
class Passage:
    version: str
    text: str
    id: Optional[str] = None  # passage ID the AI checker cited (P3, C3); None for the local check


@dataclass
class CheckResult:
    reply_id: str
    reply_text: str
    status: str
    explanation: str
    current_passage: Optional[Passage] = None
    previous_passage: Optional[Passage] = None
    suggestion: Optional[str] = None
    source: str = "Local check"
    details: dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        return STATUS_LABELS[self.status]

    def to_dict(self) -> dict:
        data = asdict(self)
        data["label"] = self.label
        return data


class ReplyChecker:
    """Interface every checker implements."""

    source = "Unknown"

    def check(self, previous: Article, current: Article, replies: list[Reply]) -> list[CheckResult]:
        raise NotImplementedError
