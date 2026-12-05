"""Reply checkers.

The server only talks to CheckerRegistry, so it never needs to know how a
checker works. "local" (rule-based, no network) is always available; "ai"
(retrieval + one language model) is available when enabled in AIConfig.
"""

from __future__ import annotations

from typing import Optional

from .ai import AIChecker, AIConfig, FakeModel, ModelClient
from .base import Article, CheckResult, Passage, Reply, ReplyChecker
from .local import LocalChecker

LOCAL = "local"
AI = "ai"


class CheckerUnavailable(Exception):
    pass


class CheckerRegistry:
    def __init__(self, ai_config: Optional[AIConfig] = None, ai_model: Optional[ModelClient] = None):
        """`ai_model` overrides the configured model (tests pass a FakeModel)."""
        self.ai_config = ai_config or AIConfig()
        self.ai_model = ai_model

    def ai_unavailable_reason(self) -> Optional[str]:
        if self.ai_model is not None:
            return None
        return self.ai_config.unavailable_reason()

    @property
    def default(self) -> str:
        return AI if self.ai_unavailable_reason() is None else LOCAL

    def options(self) -> list[dict]:
        reason = self.ai_unavailable_reason()
        model = self.ai_model.name if self.ai_model is not None else self.ai_config.model
        return [
            {"id": LOCAL, "label": "Local check", "available": True, "detail": "Text rules, no model"},
            {"id": AI, "label": "AI check", "available": reason is None, "detail": model, "reason": reason},
        ]

    def get(self, name: Optional[str] = None) -> ReplyChecker:
        name = name or self.default
        if name == LOCAL:
            return LocalChecker()
        if name == AI:
            reason = self.ai_unavailable_reason()
            if reason:
                raise CheckerUnavailable(reason)
            model = self.ai_model if self.ai_model is not None else self.ai_config.make_model()
            return AIChecker(model, top_k=self.ai_config.top_k)
        raise CheckerUnavailable(f"Unknown checker: {name!r}")


def get_checker() -> ReplyChecker:
    """The local checker (kept for Milestone 1 callers)."""
    return LocalChecker()


__all__ = [
    "AI", "LOCAL", "AIChecker", "AIConfig", "Article", "CheckResult", "CheckerRegistry",
    "CheckerUnavailable", "FakeModel", "LocalChecker", "Passage", "Reply", "ReplyChecker", "get_checker",
]
