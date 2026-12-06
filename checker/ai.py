"""AI reply checker (Milestone 2A): version-aware retrieval + one language model.

Flow for each saved reply
-------------------------
1. Retrieve passages from the previous and current article versions
   separately (checker/retrieval.py). Each passage has an ID: P1.. for the
   previous version, C1.. for the current one.
2. Send the retrieved passages and the reply to one configurable model. The
   model splits the reply into claims and, for each claim, says who it
   applies to, gives a verdict and cites passage IDs.
3. Resolve every cited ID against the passages that were actually sent.
   Unknown IDs, IDs that weren't retrieved, and IDs from the wrong version
   (a P passage cited as current evidence, or the reverse) are dropped and
   recorded as citation issues. The page only ever shows real passage text.
4. Decide the status here, in code, not in the model:
     * Needs review  - any claim is not addressed, conflicting, depends on a
                       role/plan the reply leaves open, or lacks a valid
                       current citation; or a claim is contradicted but no
                       corrected reply was produced.
     * Update needed - every claim is supported or contradicted, at least one
                       is contradicted with a valid current citation, and the
                       model wrote a corrected reply.
     * Still correct - every claim is supported by a cited current passage.
   A suggestion is only ever returned with Update needed.

The model is behind a tiny interface (ModelClient.complete), so tests use
FakeModel with recorded responses and never touch the network. Two real
clients implement it: AnthropicModel (the app's AI check) and OpenAIModel
(Milestone 3A, used by verify_corpus.py under a spend ledger).
"""

from __future__ import annotations

import importlib.util
import json
import os
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Mapping, Optional, Protocol, Union

from .base import (
    NEEDS_REVIEW,
    STILL_CORRECT,
    UPDATE_NEEDED,
    Article,
    CheckResult,
    Passage,
    Reply,
    ReplyChecker,
)
from .retrieval import CURRENT_PREFIX, PREVIOUS_PREFIX, IndexedPassage, index_article, retrieve

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_OPENAI_MODEL = "gpt-6-luna"
OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_EFFORT = "high"
DEFAULT_TOP_K = 4

SUPPORTED = "supported"
CONTRADICTED = "contradicted"
NOT_ADDRESSED = "not_addressed"
CONFLICTING = "conflicting"
DEPENDS_ON_AUDIENCE = "depends_on_audience"
VERDICTS = (SUPPORTED, CONTRADICTED, NOT_ADDRESSED, CONFLICTING, DEPENDS_ON_AUDIENCE)
REVIEW_VERDICTS = (NOT_ADDRESSED, CONFLICTING, DEPENDS_ON_AUDIENCE)

# ---------------------------------------------------------------------------
# Prompt and output schema
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You help a support lead decide whether a saved customer-support reply is still accurate after a Help Centre article was updated.

You get passages retrieved from the previous and the current version of the article, and one saved reply. Passage IDs starting with P are from the previous version; IDs starting with C are from the current version. Only the current version decides whether the reply is accurate today; the previous version is there to explain what changed.

Split the reply into its separate factual claims: each menu path, capability, file format, limit, and statement about who can do something is its own claim. For each claim give:
- claim: the claim in a short sentence.
- applies_to: who the reply says it applies to ("all users", "guests", "Pro plan", ...). Use "unspecified" when the reply doesn't say.
- article_audience: who the current article says it applies to, or "not stated".
- verdict, one of:
  - supported: a current passage states it, for the audience the reply addresses.
  - contradicted: a current passage clearly states something incompatible with it (a different menu path, a removed or prohibited feature, ...).
  - not_addressed: the current passages don't say whether it is true. Never infer support from silence or from a related statement; "you can download any report" does not say anything about guests.
  - conflicting: current passages disagree with each other about it.
  - depends_on_audience: the current article gives different answers for different roles or plans, and the reply doesn't say which one applies.
- current_evidence: IDs of the C passages that support, contradict, or come closest to the claim. Cite only C IDs here.
- previous_evidence: IDs of the P passages that show what the previous version said about it, if any. Cite only P IDs here.
- changed_from_previous: true if the previous and current versions say different things about this claim.
- reason: one or two sentences a support lead can read, quoting the deciding words.

Cite only passage IDs you were given. Don't use outside knowledge about the product.

suggested_reply: only when every claim is supported or contradicted and the current passages give everything needed to correct each contradicted claim. Keep the original wording and change only what is wrong. Otherwise use an empty string.

summary: one sentence for the support lead."""

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "applies_to": {"type": "string"},
                    "article_audience": {"type": "string"},
                    "verdict": {"type": "string", "enum": list(VERDICTS)},
                    "current_evidence": {"type": "array", "items": {"type": "string"}},
                    "previous_evidence": {"type": "array", "items": {"type": "string"}},
                    "changed_from_previous": {"type": "boolean"},
                    "reason": {"type": "string"},
                },
                "required": [
                    "claim", "applies_to", "article_audience", "verdict",
                    "current_evidence", "previous_evidence", "changed_from_previous", "reason",
                ],
                "additionalProperties": False,
            },
        },
        "summary": {"type": "string"},
        "suggested_reply": {"type": "string"},
    },
    "required": ["claims", "summary", "suggested_reply"],
    "additionalProperties": False,
}


def _passages_block(tag: str, version: str, passages: list[IndexedPassage]) -> str:
    lines = [f'<{tag} version="{version}">']
    lines += [f'<passage id="{p.id}">{p.text}</passage>' for p in passages]
    lines.append(f"</{tag}>")
    return "\n".join(lines)


def build_prompt(
    reply: Reply,
    previous: Article,
    current: Article,
    previous_passages: list[IndexedPassage],
    current_passages: list[IndexedPassage],
) -> str:
    return "\n\n".join([
        f"Previous version: {previous.version}. Current version: {current.version}.",
        _passages_block("previous_article", previous.version, previous_passages),
        _passages_block("current_article", current.version, current_passages),
        f"<saved_reply>{reply.text}</saved_reply>",
        "Check every claim in the saved reply against the current article.",
    ])


# ---------------------------------------------------------------------------
# Model clients
# ---------------------------------------------------------------------------


class ModelError(Exception):
    """The model could not produce a usable answer for one reply.

    `usage` carries the provider's token counts when it billed the call anyway
    (for example an answer cut off at the output limit), so a spend ledger can
    reconcile it. None means the usage is unknown.
    """

    def __init__(self, message: str = "", usage: Optional[dict] = None):
        super().__init__(message)
        self.usage = usage


@dataclass
class ModelRequest:
    reply: Reply
    previous: Article
    current: Article
    previous_passages: list[IndexedPassage]
    current_passages: list[IndexedPassage]
    system: str
    prompt: str
    schema: dict
    max_output_tokens: Optional[int] = None    # None: the client's own default
    schema_name: str = "reply_check"


@dataclass
class ModelResponse:
    data: dict
    served_by: str
    usage: Optional[dict] = None   # {"input_tokens": .., "output_tokens": ..} when the provider reports it


class ModelClient(Protocol):
    name: str

    def complete(self, request: ModelRequest) -> ModelResponse: ...


FakeAnswer = Union[dict, Exception, Callable[[ModelRequest], dict]]


class FakeModel:
    """Returns recorded responses keyed by reply ID. Used by tests and the
    compare command; never touches the network. Records every request."""

    name = "fake-model"

    def __init__(self, responses: Mapping[str, FakeAnswer]):
        self.responses = dict(responses)
        self.requests: list[ModelRequest] = []

    def complete(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        if request.reply.id not in self.responses:
            raise ModelError(f"no recorded response for {request.reply.id}")
        answer = self.responses[request.reply.id]
        if isinstance(answer, Exception):
            raise answer
        data = answer(request) if callable(answer) else answer
        return ModelResponse(json.loads(json.dumps(data)), self.name)


class AnthropicModel:
    """Claude via the official `anthropic` SDK (optional dependency).

    Structured outputs force the JSON schema above. Server-side fallbacks are
    on by default: if the model declines for policy reasons, the API retries
    on its default fallback model, and `served_by` records which model
    actually answered.
    """

    def __init__(self, model: str = DEFAULT_MODEL, effort: str = DEFAULT_EFFORT,
                 fallbacks: bool = True, timeout: float = 120.0, client=None):
        """`client` lets a caller pass a pre-built anthropic.Anthropic (tests point one at a local mock)."""
        self.name = model
        self.effort = effort
        self.fallbacks = fallbacks
        self.timeout = timeout
        self._client = client

    def request_kwargs(self, request: ModelRequest) -> dict:
        kwargs = dict(
            model=self.name,
            max_tokens=16000,
            system=request.system,
            messages=[{"role": "user", "content": request.prompt}],
            output_config={
                "effort": self.effort,
                "format": {"type": "json_schema", "schema": request.schema},
            },
        )
        if self.fallbacks:
            kwargs.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        return kwargs

    def send(self, kwargs: dict):
        """One API call; maps SDK errors to ModelError."""
        try:
            import anthropic
        except ImportError as exc:
            raise ModelError("The anthropic package isn't installed. Run: pip install -r requirements-ai.txt") from exc
        if self._client is None:
            self._client = anthropic.Anthropic(timeout=self.timeout, max_retries=2)
        try:
            return self._client.beta.messages.create(**kwargs)
        except TypeError as exc:
            if "authentication" in str(exc).lower():  # SDK found no API key or profile at all
                raise ModelError("No Anthropic credentials found. Set ANTHROPIC_API_KEY (or run `ant auth login`).") from exc
            raise
        except anthropic.AuthenticationError as exc:
            raise ModelError("Authentication failed. Set ANTHROPIC_API_KEY (or run `ant auth login`).") from exc
        except anthropic.PermissionDeniedError as exc:
            raise ModelError(f"Permission denied for model {self.name}: {exc.message}") from exc
        except anthropic.NotFoundError as exc:
            raise ModelError(f"Model not found: {self.name}") from exc
        except anthropic.RateLimitError as exc:
            raise ModelError("Rate limited by the API; try again shortly.") from exc
        except anthropic.BadRequestError as exc:
            raise ModelError(f"The API rejected the request: {exc.message}") from exc
        except anthropic.APIStatusError as exc:
            raise ModelError(f"API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise ModelError("Could not reach the API (network error).") from exc

    def complete(self, request: ModelRequest) -> ModelResponse:
        response = self.send(self.request_kwargs(request))
        if response.stop_reason == "refusal":
            raise ModelError("The model declined to check this reply.")
        if response.stop_reason == "max_tokens":
            raise ModelError("The model's answer was cut off (max_tokens).")
        text = "".join(block.text for block in response.content if block.type == "text")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ModelError("The model's answer wasn't valid JSON.") from exc
        return ModelResponse(data, getattr(response, "model", None) or self.name)


Transport = Callable[[str, dict, bytes, float], tuple[int, bytes]]


def _urllib_post(url: str, headers: dict, body: bytes, timeout: float) -> tuple[int, bytes]:
    """One HTTP POST with the standard library. urllib never retries."""
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read() or b""


def _usage(data: dict) -> Optional[dict]:
    u = data.get("usage") if isinstance(data, dict) else None
    if not isinstance(u, dict) or "input_tokens" not in u or "output_tokens" not in u:
        return None
    return {
        "input_tokens": int(u.get("input_tokens") or 0),
        "output_tokens": int(u.get("output_tokens") or 0),
        "cached_input_tokens": int((u.get("input_tokens_details") or {}).get("cached_tokens") or 0),
        "reasoning_tokens": int((u.get("output_tokens_details") or {}).get("reasoning_tokens") or 0),
    }


class OpenAIModel:
    """An OpenAI model through the Responses API with structured output (Milestone 3A).

    Uses only the standard library, so it needs no extra package. It sends
    exactly one HTTP request per `complete()` call: no automatic retries and
    no model fallback (the configured model is the only one ever requested,
    and an answer served by a different model is rejected). `store` is off.

    Every result carries the returned token usage, also when the call fails
    after the provider billed it (ModelError.usage), so the caller can
    reconcile its spend ledger. `transport` lets tests replace the HTTP call.
    """

    def __init__(self, model: str = DEFAULT_OPENAI_MODEL, api_key: Optional[str] = None,
                 max_output_tokens: int = 4000, reasoning_effort: Optional[str] = None,
                 timeout: float = 120.0, base_url: str = OPENAI_BASE_URL,
                 transport: Optional[Transport] = None):
        self.name = model
        self.api_key = api_key
        self.max_output_tokens = max_output_tokens
        self.reasoning_effort = reasoning_effort
        self.timeout = timeout
        self.base_url = base_url.rstrip("/")
        self.transport = transport or _urllib_post
        self.calls = 0

    def request_body(self, request: ModelRequest) -> dict:
        body = {
            "model": self.name,
            "instructions": request.system,
            "input": request.prompt,
            "max_output_tokens": request.max_output_tokens or self.max_output_tokens,
            "text": {"format": {"type": "json_schema", "name": request.schema_name,
                                "schema": request.schema, "strict": True}},
            "store": False,
        }
        if self.reasoning_effort:
            body["reasoning"] = {"effort": self.reasoning_effort}
        return body

    def complete(self, request: ModelRequest) -> ModelResponse:
        if not self.api_key:
            raise ModelError("OPENAI_API_KEY is not set.")
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        body = json.dumps(self.request_body(request)).encode("utf-8")
        self.calls += 1
        try:
            status, raw = self.transport(f"{self.base_url}/responses", headers, body, self.timeout)
        except Exception as exc:  # timeout, DNS, connection reset: the provider may or may not have billed it
            raise ModelError(f"Could not reach the OpenAI API ({type(exc).__name__}). Usage unknown.") from exc
        try:
            data = json.loads(raw.decode("utf-8")) if raw else {}
        except (UnicodeDecodeError, json.JSONDecodeError):
            data = {}
        usage = _usage(data)
        if status != 200:
            err = data.get("error") if isinstance(data, dict) else None
            message = (err or {}).get("message") if isinstance(err, dict) else None
            raise ModelError(f"OpenAI API error {status}: {message or 'no details'}", usage)

        served = str(data.get("model") or "")
        if served and not served.startswith(self.name):
            raise ModelError(f"Answer came from {served}, not {self.name}; rejected (no model fallback).", usage)
        if data.get("status") == "incomplete":
            reason = (data.get("incomplete_details") or {}).get("reason") or "unknown"
            raise ModelError(f"The model's answer was incomplete ({reason}).", usage)
        if data.get("status") not in (None, "completed"):
            raise ModelError(f"The response status was {data.get('status')!r}.", usage)

        texts, refusal = [], None
        for item in data.get("output") or []:
            if item.get("type") != "message":
                continue
            for part in item.get("content") or []:
                if part.get("type") == "output_text":
                    texts.append(part.get("text") or "")
                elif part.get("type") == "refusal":
                    refusal = part.get("refusal") or "refused"
        if refusal is not None:
            raise ModelError(f"The model declined to check this reply: {refusal}", usage)
        try:
            parsed = json.loads("".join(texts))
        except json.JSONDecodeError as exc:
            raise ModelError("The model's answer wasn't valid JSON.", usage) from exc
        return ModelResponse(parsed, served or self.name, usage)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class AIConfig:
    enabled: bool = False
    model: str = DEFAULT_MODEL
    effort: str = DEFAULT_EFFORT
    top_k: int = DEFAULT_TOP_K
    fallbacks: bool = True

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "AIConfig":
        env = os.environ if env is None else env
        truthy = {"1", "true", "yes", "on"}
        return cls(
            enabled=env.get("CHECKER_AI", "").strip().lower() in truthy,
            model=env.get("CHECKER_MODEL", "").strip() or DEFAULT_MODEL,
            effort=env.get("CHECKER_EFFORT", "").strip() or DEFAULT_EFFORT,
            top_k=int(env.get("CHECKER_TOP_K", "").strip() or DEFAULT_TOP_K),
            fallbacks=env.get("CHECKER_FALLBACKS", "1").strip().lower() in truthy,
        )

    def unavailable_reason(self) -> Optional[str]:
        if not self.enabled:
            return "AI check is off. Start the server with --ai (or set CHECKER_AI=1)."
        if importlib.util.find_spec("anthropic") is None:
            return "The anthropic package isn't installed. Run: pip install -r requirements-ai.txt"
        return None

    def make_model(self) -> ModelClient:
        return AnthropicModel(self.model, self.effort, self.fallbacks)


# ---------------------------------------------------------------------------
# Parsing, citation resolution and status rules
# ---------------------------------------------------------------------------


def parse_model_output(data: object) -> dict:
    """Validate the model's JSON. Raises ModelError if the shape is wrong."""
    if not isinstance(data, dict):
        raise ModelError("The model's answer wasn't a JSON object.")
    claims = data.get("claims")
    if not isinstance(claims, list) or not claims:
        raise ModelError("The model didn't list any claims.")
    parsed = []
    for i, c in enumerate(claims, 1):
        if not isinstance(c, dict):
            raise ModelError(f"Claim {i} isn't an object.")
        verdict = c.get("verdict")
        if verdict not in VERDICTS:
            raise ModelError(f"Claim {i} has an unknown verdict: {verdict!r}.")
        cur = c.get("current_evidence") or []
        prev = c.get("previous_evidence") or []
        if not isinstance(cur, list) or not isinstance(prev, list):
            raise ModelError(f"Claim {i} has evidence that isn't a list of IDs.")
        parsed.append({
            "claim": str(c.get("claim", "")).strip(),
            "applies_to": str(c.get("applies_to", "")).strip() or "unspecified",
            "article_audience": str(c.get("article_audience", "")).strip() or "not stated",
            "verdict": verdict,
            "current_evidence": [str(x).strip() for x in cur],
            "previous_evidence": [str(x).strip() for x in prev],
            "changed_from_previous": bool(c.get("changed_from_previous", False)),
            "reason": str(c.get("reason", "")).strip(),
        })
    return {
        "claims": parsed,
        "summary": str(data.get("summary", "")).strip(),
        "suggested_reply": str(data.get("suggested_reply") or "").strip(),
    }


def _passage_dict(p: IndexedPassage) -> dict:
    return {"id": p.id, "version": p.version, "text": p.text}


def _resolve(
    ids: list[str],
    want: str,
    retrieved: dict[str, IndexedPassage],
    all_ids: dict[str, set[str]],
    claim_index: int,
    field_name: str,
    issues: list[dict],
) -> list[IndexedPassage]:
    """Map cited IDs to retrieved passages of the wanted version; log the rest."""
    resolved: list[IndexedPassage] = []
    other = PREVIOUS_PREFIX if want == CURRENT_PREFIX else CURRENT_PREFIX
    for pid in ids:
        if pid in retrieved and pid.startswith(want):
            if retrieved[pid] not in resolved:
                resolved.append(retrieved[pid])
            continue
        if pid.startswith(other) and (pid in retrieved or pid in all_ids[other]):
            problem = "wrong_version"
        elif pid in all_ids[want]:
            problem = "not_retrieved"
        else:
            problem = "unknown_id"
        issues.append({"claim": claim_index, "field": field_name, "id": pid, "problem": problem})
    return resolved


def assess(
    reply: Reply,
    previous: Article,
    current: Article,
    previous_index: list[IndexedPassage],
    current_index: list[IndexedPassage],
    previous_hits: list[IndexedPassage],
    current_hits: list[IndexedPassage],
    output: dict,
    model_name: str,
    served_by: str,
    source: str,
) -> CheckResult:
    retrieved = {p.id: p for p in previous_hits + current_hits}
    all_ids = {
        PREVIOUS_PREFIX: {p.id for p in previous_index},
        CURRENT_PREFIX: {p.id for p in current_index},
    }
    issues: list[dict] = []
    claims = []
    for i, c in enumerate(output["claims"]):
        cur = _resolve(c["current_evidence"], CURRENT_PREFIX, retrieved, all_ids, i, "current_evidence", issues)
        prev = _resolve(c["previous_evidence"], PREVIOUS_PREFIX, retrieved, all_ids, i, "previous_evidence", issues)
        final, note = c["verdict"], None
        if c["verdict"] in (SUPPORTED, CONTRADICTED) and not cur:
            final = NOT_ADDRESSED
            note = (
                f"The model said “{c['verdict'].replace('_', ' ')}” but cited no passage from "
                f"{current.version}, so this claim is treated as unverified."
            )
        claims.append({
            "claim": c["claim"],
            "applies_to": c["applies_to"],
            "article_audience": c["article_audience"],
            "model_verdict": c["verdict"],
            "verdict": final,
            "changed_from_previous": c["changed_from_previous"],
            "reason": c["reason"],
            "note": note,
            "current": [_passage_dict(p) for p in cur],
            "previous": [_passage_dict(p) for p in prev],
        })

    verdicts = [c["verdict"] for c in claims]
    suggestion = output["suggested_reply"]
    suggestion_ok = bool(suggestion) and suggestion.strip() != reply.text.strip()

    if any(v in REVIEW_VERDICTS for v in verdicts):
        status = NEEDS_REVIEW
        focus = next(c for c in claims if c["verdict"] in REVIEW_VERDICTS)
    elif CONTRADICTED in verdicts and not suggestion_ok:
        status = NEEDS_REVIEW
        focus = next(c for c in claims if c["verdict"] == CONTRADICTED)
    elif CONTRADICTED in verdicts:
        status = UPDATE_NEEDED
        focus = next(c for c in claims if c["verdict"] == CONTRADICTED)
    else:
        status = STILL_CORRECT
        focus = claims[0]

    explanation = _explain(status, focus, claims, current, suggestion_ok)
    cur_p = focus["current"][0] if focus["current"] else None
    prev_p = focus["previous"][0] if focus["previous"] else None
    withheld = bool(suggestion) and status != UPDATE_NEEDED

    return CheckResult(
        reply_id=reply.id,
        reply_text=reply.text,
        status=status,
        explanation=explanation,
        current_passage=Passage(cur_p["version"], cur_p["text"], cur_p["id"]) if cur_p else None,
        previous_passage=Passage(prev_p["version"], prev_p["text"], prev_p["id"]) if prev_p else None,
        suggestion=suggestion if status == UPDATE_NEEDED else None,
        source=source,
        details={
            "passage_role": "confirms" if status != NEEDS_REVIEW else "closest",
            "model": model_name,
            "served_by": served_by,
            "summary": output["summary"],
            "claims": claims,
            "citation_issues": issues,
            "suggestion_withheld": withheld,
            "retrieved": {
                "previous": [p.id for p in previous_hits],
                "current": [p.id for p in current_hits],
            },
        },
    )


_REVIEW_PHRASES = {
    NOT_ADDRESSED: "{v} doesn't confirm this",
    CONFLICTING: "passages in {v} disagree about this",
    DEPENDS_ON_AUDIENCE: "in {v} the answer depends on a role or plan the reply doesn't specify",
}


def _explain(status: str, focus: dict, claims: list[dict], current: Article, suggestion_ok: bool) -> str:
    v = current.version
    claim = (focus["claim"] or "this reply").rstrip(". ")
    reason = focus["note"] or focus["reason"]
    if status == STILL_CORRECT:
        n = len(claims)
        return f"{v} supports {'the claim' if n == 1 else f'all {n} claims'} in this reply. {focus['reason']}".strip()
    if status == UPDATE_NEEDED:
        return f"{v} contradicts “{claim}”. {reason}".strip()
    if focus["verdict"] == CONTRADICTED and not suggestion_ok:
        return (
            f"{v} contradicts “{claim}”, but the model couldn't write a corrected reply from the article. "
            f"{reason}"
        ).strip()
    phrase = _REVIEW_PHRASES[focus["verdict"]].format(v=v)
    others = sum(1 for c in claims if c["verdict"] != SUPPORTED) - 1
    more = f" ({others} more claim{'s' if others != 1 else ''} also need{'s' if others == 1 else ''} attention.)" if others > 0 else ""
    return f"“{claim}”: {phrase}. {reason}{more}".strip()


# ---------------------------------------------------------------------------
# The checker
# ---------------------------------------------------------------------------


class AIChecker(ReplyChecker):
    source = "AI check"

    def __init__(self, model: ModelClient, top_k: int = DEFAULT_TOP_K, max_workers: int = 4):
        self.model = model
        self.top_k = top_k
        self.max_workers = max_workers

    def check(self, previous: Article, current: Article, replies: list[Reply]) -> list[CheckResult]:
        previous_index = index_article(previous, PREVIOUS_PREFIX)
        current_index = index_article(current, CURRENT_PREFIX)

        def one(reply: Reply) -> CheckResult:
            return self.check_one(previous, current, reply, previous_index, current_index)

        if len(replies) <= 1 or self.max_workers <= 1:
            return [one(r) for r in replies]
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(replies))) as pool:
            return list(pool.map(one, replies))

    def check_one(
        self,
        previous: Article,
        current: Article,
        reply: Reply,
        previous_index: Optional[list[IndexedPassage]] = None,
        current_index: Optional[list[IndexedPassage]] = None,
    ) -> CheckResult:
        previous_index = previous_index if previous_index is not None else index_article(previous, PREVIOUS_PREFIX)
        current_index = current_index if current_index is not None else index_article(current, CURRENT_PREFIX)
        previous_hits = retrieve(previous_index, reply.text, self.top_k)
        current_hits = retrieve(current_index, reply.text, self.top_k)
        request = ModelRequest(
            reply=reply,
            previous=previous,
            current=current,
            previous_passages=previous_hits,
            current_passages=current_hits,
            system=SYSTEM_PROMPT,
            prompt=build_prompt(reply, previous, current, previous_hits, current_hits),
            schema=OUTPUT_SCHEMA,
        )
        try:
            response = self.model.complete(request)
            output = parse_model_output(response.data)
        except Exception as exc:  # any failure -> Needs review, never a confirmation
            message = str(exc) if isinstance(exc, ModelError) else f"{type(exc).__name__}: {exc}"
            message = message[:1].upper() + message[1:]
            return CheckResult(
                reply_id=reply.id,
                reply_text=reply.text,
                status=NEEDS_REVIEW,
                explanation=f"The AI check couldn't run for this reply, so nothing was verified. {message}",
                source=self.source,
                details={"model": self.model.name, "error": message, "claims": [], "citation_issues": []},
            )
        return assess(
            reply, previous, current, previous_index, current_index,
            previous_hits, current_hits, output, self.model.name, response.served_by, self.source,
        )
