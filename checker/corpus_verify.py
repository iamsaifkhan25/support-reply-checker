"""Claim verifier over the Cedarline corpus (Milestone 3A).

For one saved reply:

1. Retrieve up to k passages from the previous release and k from the
   current release with the Milestone 2B search (semantic by default), using
   the case's plan and role when they are set. Every passage keeps its
   original evidence ID, release and exact source location (file § heading,
   CSV row and line, or PDF page).
2. Send the model only the saved reply, its scope and those passages. Labels,
   expected citations and example corrections are never read here; they stay
   in checker/verify_eval.py (the scorer).
3. The model returns, per claim: the exact span of the reply, a verdict, and
   citations (evidence ID + exact quote + stance).
4. Python checks everything and decides the status (`decide`):
   * the span really is in the reply, and the spans together cover every
     content word of the reply, including each role or plan it names;
   * each cited ID was retrieved for this case, from the right release
     (supports/contradicts/context: current; previous: previous release);
   * each quote appears in that passage's source text; a permission row's
     condition must be part of the quote;
   * a claim naming a role or plan is only verified by evidence that is
     scoped to it or names it;
   * a plan- or role-scoped rule can't settle a reply whose plan or role is
     unspecified.

   Still correct: every claim verified as supported.
   Update needed: at least one claim verified as contradicted, all others
     verified as supported, and a corrected draft that keeps every supported
     claim and its conditions.
   Needs review: anything else (omitted claim, missing/invalid/conflicting
     evidence, unclear role or plan, failed model call). No draft is shown.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from .ai import ModelRequest
from .base import NEEDS_REVIEW, STATUS_LABELS, STILL_CORRECT, UPDATE_NEEDED, Article, Reply
from .corpus import DEFAULT_CORPUS_DIR, EVALUATION_DIR, Corpus, CorpusPassage, load_replies
from .local import _stem, _words
from .retrieval import tokens
from .search import CorpusSearch

PILOT_REPLY_IDS = ("R01", "R03", "R04", "R07", "R09", "R11", "R22", "R28", "R32", "R35")
DEFAULT_METHOD = "semantic"
DEFAULT_TOP_K = 5
SCHEMA_NAME = "claim_verification"

SUPPORTED = "supported"
CONTRADICTED = "contradicted"
NOT_ADDRESSED = "not_addressed"
CONFLICTING = "conflicting"
DEPENDS_ON_AUDIENCE = "depends_on_audience"
UNVERIFIED = "unverified"        # set by code: the model's verdict lacks valid evidence
MODEL_VERDICTS = (SUPPORTED, CONTRADICTED, NOT_ADDRESSED, CONFLICTING, DEPENDS_ON_AUDIENCE)

SUPPORTS, CONTRADICTS, CONTEXT, PREVIOUS = "supports", "contradicts", "context", "previous"
STANCES = (SUPPORTS, CONTRADICTS, CONTEXT, PREVIOUS)
DECIDING = (SUPPORTS, CONTRADICTS)

MIN_QUOTE_CHARS = 8

# Roles and plans a reply can name. Role words are case-insensitive; plan
# names only count capitalised in a reply ("Pro", "Free"), since "free" is
# also an ordinary word.
ROLE_TERMS = {
    "guest": re.compile(r"\bguests?\b", re.I),
    "member": re.compile(r"\bmembers?\b", re.I),
    "workspace_admin": re.compile(r"\b(?:workspace\s+)?admin(?:istrator)?s?\b", re.I),
}
PLAN_TERMS = {
    "pro": re.compile(r"\bPro\b"),
    "free": re.compile(r"\bFree\b"),
}
# Words that narrow a statement; a draft must keep the ones its kept claims use.
CONDITION_WORDS = {"only", "explicitly", "unless", "except", "must", "requires", "required", "if", "cannot", "not"}


# ----------------------------------------------------------------------------- inputs

@dataclass(frozen=True)
class CaseInput:
    """What the verifier may know about a case: no labels."""
    case_id: str
    reply_id: str
    text: str
    plan: Optional[str]
    role: Optional[str]
    previous_release: str
    current_release: str


INPUT_FIELDS = ("case_id", "reply_id", "previous_release", "current_release")


def load_case_inputs(reply_ids=PILOT_REPLY_IDS, split: str = "development",
                     root: Optional[Path | str] = None) -> list[CaseInput]:
    """The release pair comes from the case file; only INPUT_FIELDS are copied.
    Reply text and scope come from saved_replies.json."""
    root = Path(root) if root is not None else DEFAULT_CORPUS_DIR
    data = json.loads((root / EVALUATION_DIR / f"{split}.json").read_text(encoding="utf-8"))
    by_reply = {c["reply_id"]: {k: c[k] for k in INPUT_FIELDS} for c in data["cases"]}
    replies = load_replies(root)
    out = []
    for rid in reply_ids:
        if rid not in by_reply:
            raise KeyError(f"No {split} case for reply {rid}")
        c, r = by_reply[rid], replies[rid]
        scope = r.get("scope") or {}
        out.append(CaseInput(c["case_id"], rid, r["text"], scope.get("plan"), scope.get("role"),
                             c["previous_release"], c["current_release"]))
    return out


# ----------------------------------------------------------------------------- retrieval

@dataclass
class Evidence:
    method: str
    embedder: Optional[str]
    previous: list[CorpusPassage]
    current: list[CorpusPassage]

    def by_id(self) -> dict[str, CorpusPassage]:
        return {p.evidence_id: p for p in self.previous + self.current}

    def revision(self) -> str:
        """Hash of the exact evidence sent, so an edited source never reuses an old conclusion."""
        h = hashlib.sha256()
        for p in self.previous + self.current:
            h.update(f"{p.evidence_id}\x00{p.location}\x00{p.text}\x01".encode("utf-8"))
        return h.hexdigest()


def retrieve_evidence(search: CorpusSearch, case: CaseInput, method: str = DEFAULT_METHOD,
                      k: int = DEFAULT_TOP_K) -> Evidence:
    prev = search.search(case.text, case.previous_release, method=method, plan=case.plan, role=case.role, k=k)
    cur = search.search(case.text, case.current_release, method=method, plan=case.plan, role=case.role, k=k)
    embedder = getattr(search.embedder, "name", None) if method != "keyword" else None
    return Evidence(method, embedder, [h.passage for h in prev.hits], [h.passage for h in cur.hits])


# ----------------------------------------------------------------------------- prompt

SYSTEM_PROMPT = """\
You check whether a saved customer-support reply for Cedarline Reports is still accurate in the current release.

You get the saved reply, who it applies to (plan and role, or "unspecified"), and evidence passages retrieved from the previous release and the current release. Each passage has an evidence ID, a release, a source location and a scope. Only current-release evidence decides whether the reply is accurate today. Previous-release evidence only explains what changed. Use no outside knowledge.

Split the reply into its separate factual claims: each menu path, file format, error code, limit, visibility rule and statement about who may do something is its own claim. A statement that a role or plan may do something is a claim about that role or plan; a passage about the action in general does not establish it.

For each claim return:
- span: the exact words of the saved reply that make the claim, copied character for character (keep arrows and punctuation). Together the spans must cover every factual statement in the reply, including every role, plan and condition it names.
- claim: the claim as one short sentence.
- verdict:
  - supported: current evidence states it, for the role and plan the reply addresses, including any condition the evidence attaches.
  - contradicted: current evidence clearly states something incompatible with it.
  - not_addressed: the current evidence does not say. Never infer support from silence or from a related statement.
  - conflicting: current sources disagree with each other about it.
  - depends_on_audience: the current evidence gives different answers for different plans or roles and the reply leaves open which applies.
- citations: evidence for the verdict. Each has evidence_id (exactly as given), quote (words copied exactly from that passage's text, including any condition it states) and stance:
  - supports / contradicts: current-release passages that decide the claim;
  - context: related current-release passages that don't decide it;
  - previous: previous-release passages showing what the reply was based on.
- reason: one or two sentences for a support lead.

corrected_reply: only when at least one claim is contradicted and every other claim is supported. Keep the original wording, change only what the evidence contradicts, and keep every supported claim and condition. Otherwise an empty string.

summary: one sentence for the support lead."""

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "span": {"type": "string"},
                    "claim": {"type": "string"},
                    "verdict": {"type": "string", "enum": list(MODEL_VERDICTS)},
                    "citations": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "evidence_id": {"type": "string"},
                                "quote": {"type": "string"},
                                "stance": {"type": "string", "enum": list(STANCES)},
                            },
                            "required": ["evidence_id", "quote", "stance"],
                            "additionalProperties": False,
                        },
                    },
                    "reason": {"type": "string"},
                },
                "required": ["span", "claim", "verdict", "citations", "reason"],
                "additionalProperties": False,
            },
        },
        "corrected_reply": {"type": "string"},
        "summary": {"type": "string"},
    },
    "required": ["claims", "corrected_reply", "summary"],
    "additionalProperties": False,
}


def _passage_xml(p: CorpusPassage) -> str:
    return (f'<passage id="{p.evidence_id}" release="{p.release}" source="{p.location}" scope="{p.scope_label}">\n'
            f"{p.text}\n</passage>")


def build_prompt(case: CaseInput, evidence: Evidence, effective: Optional[dict] = None) -> str:
    effective = effective or {}

    def block(tag, release, passages):
        eff = f' effective="{effective[release]}"' if release in effective else ""
        inner = "\n".join(_passage_xml(p) for p in passages) or "(no passages retrieved)"
        return f'<{tag} release="{release}"{eff}>\n{inner}\n</{tag}>'

    return "\n\n".join([
        f"Previous release: {case.previous_release}. Current release: {case.current_release}.",
        f"Applicable scope: plan = {case.plan or 'unspecified'}; role = {case.role or 'unspecified'}.",
        block("previous_release_evidence", case.previous_release, evidence.previous),
        block("current_release_evidence", case.current_release, evidence.current),
        f"<saved_reply>{case.text}</saved_reply>",
        "Check every claim in the saved reply against the current-release evidence.",
    ])


def make_request(case: CaseInput, evidence: Evidence, corpus: Optional[Corpus] = None,
                 max_output_tokens: Optional[int] = None) -> ModelRequest:
    effective = corpus.releases if corpus is not None else None
    return ModelRequest(
        reply=Reply(case.reply_id, case.text),
        previous=Article(case.previous_release, ""),
        current=Article(case.current_release, ""),
        previous_passages=[], current_passages=[],
        system=SYSTEM_PROMPT,
        prompt=build_prompt(case, evidence, effective),
        schema=OUTPUT_SCHEMA,
        max_output_tokens=max_output_tokens,
        schema_name=SCHEMA_NAME,
    )


def prompt_hash(request: ModelRequest) -> str:
    blob = json.dumps([request.system, request.prompt, request.schema], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------------- checks

_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', " ": " "})


def norm(text: str) -> str:
    """Whitespace, Unicode form and curly quotes only. Words, case, arrows and
    punctuation must match exactly."""
    return " ".join(unicodedata.normalize("NFKC", text or "").translate(_QUOTES).split())


def audience_terms(text: str) -> set[str]:
    """Roles and plans a reply (or span) names explicitly."""
    found = {f"role:{r}" for r, rx in ROLE_TERMS.items() if rx.search(text)}
    found |= {f"plan:{p}" for p, rx in PLAN_TERMS.items() if rx.search(text)}
    return found


def passage_addresses(p: CorpusPassage, term: str) -> bool:
    """True if the passage is scoped to the role/plan or names it."""
    kind, value = term.split(":", 1)
    if kind == "role":
        return bool((p.roles and value in p.roles) or ROLE_TERMS[value].search(p.text))
    return bool((p.plans and value in p.plans) or re.search(rf"\b{value}\b", p.text, re.I))


def _content(text: str) -> set[str]:
    return set(tokens(text))


def _condition_words(text: str) -> set[str]:
    return {w for w in _words(text) if w in CONDITION_WORDS}


def check_citation(c: dict, case: CaseInput, evidence: Evidence, corpus_ids: set[str]) -> dict:
    """Return the citation with `valid` and, if not valid, `problem`."""
    retrieved = evidence.by_id()
    eid, quote, stance = c["evidence_id"], c["quote"], c["stance"]
    want = case.previous_release if stance == PREVIOUS else case.current_release
    out = {"evidence_id": eid, "stance": stance, "quote": quote, "release": None, "location": None,
           "valid": False, "problem": None}
    p = retrieved.get(eid)
    if p is None:
        release = eid.split(":", 1)[0] if ":" in eid else None
        if eid in corpus_ids and release != want:
            out["problem"] = "wrong_release"
        elif eid in corpus_ids:
            out["problem"] = "not_retrieved"
        else:
            out["problem"] = "unknown_id"
        return out
    out.update(release=p.release, location=p.location)
    if p.release != want:
        out["problem"] = "wrong_release"
        return out
    nq = norm(quote)
    if len(nq) < MIN_QUOTE_CHARS or len(_words(nq)) < 2:
        out["problem"] = "quote_too_short"
        return out
    if nq not in norm(p.text):
        out["problem"] = "quote_not_in_source"
        return out
    condition = (p.fields or {}).get("condition") if p.kind == "csv" else None
    if stance in DECIDING and condition and norm(condition) not in nq:
        out["problem"] = "condition_not_quoted"
        out["condition"] = condition
        return out
    out["valid"] = True
    if condition:
        out["condition"] = condition
    return out


def parse_output(data: object) -> dict:
    """Shape check of the model's JSON; raises ValueError if unusable."""
    if not isinstance(data, dict) or not isinstance(data.get("claims"), list) or not data["claims"]:
        raise ValueError("The model returned no claims.")
    claims = []
    for i, c in enumerate(data["claims"], 1):
        if not isinstance(c, dict) or c.get("verdict") not in MODEL_VERDICTS:
            raise ValueError(f"Claim {i} is malformed or has an unknown verdict.")
        cits = c.get("citations") or []
        if not isinstance(cits, list):
            raise ValueError(f"Claim {i} citations aren't a list.")
        parsed_cits = []
        for x in cits:
            if not isinstance(x, dict) or x.get("stance") not in STANCES:
                raise ValueError(f"Claim {i} has a malformed citation.")
            parsed_cits.append({"evidence_id": str(x.get("evidence_id", "")).strip(),
                                "quote": str(x.get("quote", "")), "stance": x["stance"]})
        claims.append({"span": str(c.get("span", "")), "claim": str(c.get("claim", "")).strip(),
                       "verdict": c["verdict"], "citations": parsed_cits, "reason": str(c.get("reason", "")).strip()})
    return {"claims": claims, "corrected_reply": str(data.get("corrected_reply") or "").strip(),
            "summary": str(data.get("summary") or "").strip()}


# ----------------------------------------------------------------------------- decision

@dataclass
class Decision:
    status: str
    explanation: str
    claims: list[dict]
    issues: list[str]
    draft: Optional[str] = None
    draft_withheld: bool = False
    omitted_terms: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        return STATUS_LABELS[self.status]

    def citations(self) -> list[dict]:
        """Verified citations across claims, for the run record."""
        return [{"claim": i, "evidence_id": c["evidence_id"], "release": c["release"], "location": c["location"],
                 "stance": c["stance"], "quote": c["quote"]}
                for i, cl in enumerate(self.claims) for c in cl["citations"] if c["valid"]]


def failed(message: str) -> Decision:
    return Decision(NEEDS_REVIEW, f"The model check couldn't run, so nothing was verified. {message}",
                    claims=[], issues=[f"model_failed: {message}"])


def decide(case: CaseInput, evidence: Evidence, output: dict, corpus_ids: set[str]) -> Decision:
    reply_norm = norm(case.text)
    reply_terms = audience_terms(case.text)
    plan_open = case.plan is None and not any(t.startswith("plan:") for t in reply_terms)
    role_open = case.role is None and not any(t.startswith("role:") for t in reply_terms)
    retrieved = evidence.by_id()
    issues: list[str] = []
    claims: list[dict] = []
    covered_tokens: set[str] = set()
    covered_terms: set[str] = set()

    for i, c in enumerate(output["claims"]):
        cits = [check_citation(x, case, evidence, corpus_ids) for x in c["citations"]]
        for x in cits:
            if not x["valid"]:
                issues.append(f"claim {i + 1}: {x['evidence_id']} ({x['stance']}) {x['problem']}")
        notes: list[str] = []
        span_ok = bool(norm(c["span"])) and norm(c["span"]) in reply_norm
        final = c["verdict"]
        if not span_ok:
            notes.append("The span is not text from the saved reply.")
            final = UNVERIFIED
        else:
            covered_tokens |= _content(c["span"])
        span_terms = audience_terms(c["span"]) if span_ok else set()

        deciding = [x for x in cits if x["valid"] and x["stance"] in DECIDING]
        # Viewing permission cannot establish downloading permission. Check
        # the quoted text (or the CSV's explicit action), not unrelated text
        # elsewhere in the passage. Keep quote validity separate from relevance.
        if "download" in _content(c["span"]):
            relevant = [x for x in deciding if "download" in _content(x["quote"])
                        or (retrieved[x["evidence_id"]].fields or {}).get("action") == "download_report"]
            if len(relevant) < len(deciding):
                notes.append("A cited quote does not address downloading; viewing permission is not download permission.")
            deciding = relevant
        sup = [x for x in deciding if x["stance"] == SUPPORTS]
        con = [x for x in deciding if x["stance"] == CONTRADICTS]
        dec_passages = [retrieved[x["evidence_id"]] for x in deciding]

        if final in (SUPPORTED, CONTRADICTED):
            if sup and con:
                final = CONFLICTING
                notes.append("Verified current evidence both supports and contradicts this claim.")
            elif final == SUPPORTED and not sup:
                final = UNVERIFIED
                notes.append(f"No verified {case.current_release} quote supports it.")
            elif final == CONTRADICTED and not con:
                final = UNVERIFIED
                notes.append(f"No verified {case.current_release} quote contradicts it.")
        if final in (SUPPORTED, CONTRADICTED):
            unaddressed = [t for t in sorted(span_terms) if not any(passage_addresses(p, t) for p in dec_passages)]
            if unaddressed:
                final = UNVERIFIED
                notes.append("No verified evidence covers " + ", ".join(t.split(":")[1].replace("_", " ")
                                                                     for t in unaddressed) + " for this claim.")
        if final in (SUPPORTED, CONTRADICTED):
            if plan_open and any(p.plans for p in dec_passages):
                final = DEPENDS_ON_AUDIENCE
                notes.append("The deciding evidence is a plan-specific rule, and the reply's plan is unspecified.")
            elif role_open and any(p.roles for p in dec_passages):
                final = DEPENDS_ON_AUDIENCE
                notes.append("The deciding evidence is a role-specific rule, and the reply's role is unspecified.")
        covered_terms |= span_terms  # named in a real span; an unverified claim goes to review on its own

        claims.append({"span": c["span"], "claim": c["claim"], "model_verdict": c["verdict"], "verdict": final,
                       "reason": c["reason"], "notes": notes, "citations": cits})

    # Omission: every content word and every named role/plan must be in some claim span.
    missing_words = sorted(_content(case.text) - covered_tokens)
    missing_terms = sorted(reply_terms - covered_terms)
    omitted = sorted(set(missing_words) | {t.split(":")[1] for t in missing_terms})
    if omitted:
        issues.append("omitted: no claim covers " + ", ".join(omitted))

    verdicts = [c["verdict"] for c in claims]
    draft = output["corrected_reply"]
    if omitted or any(v not in (SUPPORTED, CONTRADICTED) for v in verdicts):
        status = NEEDS_REVIEW
    elif CONTRADICTED in verdicts:
        problems = draft_problems(case, claims, draft)
        if problems:
            issues += [f"draft: {p}" for p in problems]
            status = NEEDS_REVIEW
        else:
            status = UPDATE_NEEDED
    else:
        status = STILL_CORRECT

    explanation = _explain(status, case, claims, omitted, issues)
    return Decision(
        status=status, explanation=explanation, claims=claims, issues=issues,
        draft=draft if status == UPDATE_NEEDED else None,
        draft_withheld=bool(draft) and status != UPDATE_NEEDED,
        omitted_terms=omitted,
    )


def draft_problems(case: CaseInput, claims: list[dict], draft: str) -> list[str]:
    """Why a corrected draft can't be offered (empty list: it can)."""
    if not draft:
        return ["the model wrote no corrected reply"]
    if norm(draft) == norm(case.text):
        return ["the corrected reply is identical to the saved reply"]
    problems = []
    d_tokens, d_words = _content(draft), set(_words(draft))
    for c in claims:
        if c["verdict"] == SUPPORTED:
            lost = sorted(_content(c["span"]) - d_tokens)
            if lost:
                problems.append(f"drops supported claim “{c['span']}” ({', '.join(lost)})")
            lost_cond = sorted(_condition_words(c["span"]) - d_words)
            if lost_cond:
                problems.append(f"drops condition word(s) {', '.join(lost_cond)} from “{c['span']}”")
        elif c["verdict"] == CONTRADICTED and norm(c["span"]) in norm(draft):
            problems.append(f"still contains the contradicted text “{c['span']}”")
    lost_terms = sorted(t for t in audience_terms(case.text) if t not in audience_terms(draft))
    if lost_terms:
        problems.append("drops the audience " + ", ".join(t.split(":")[1] for t in lost_terms))
    return problems


def _explain(status: str, case: CaseInput, claims: list[dict], omitted: list[str], issues: list[str]) -> str:
    v = case.current_release
    if status == STILL_CORRECT:
        n = len(claims)
        return f"{v} evidence supports {'the claim' if n == 1 else f'all {n} claims'} in this reply, with verified quotes."
    if status == UPDATE_NEEDED:
        bad = [c for c in claims if c["verdict"] == CONTRADICTED]
        return f"{v} evidence contradicts “{bad[0]['span']}”." + (
            f" {len(claims) - len(bad)} other claim(s) still hold and are kept in the draft." if len(claims) > len(bad) else "")
    parts = []
    if omitted:
        parts.append(f"No claim was checked for: {', '.join(omitted)}.")
    for c in claims:
        if c["verdict"] in (SUPPORTED, CONTRADICTED):
            continue
        why = " ".join(c["notes"]) or c["reason"]
        parts.append(f"“{c['span'] or c['claim']}”: {c['verdict'].replace('_', ' ')}. {why}".strip())
    if not parts:
        parts += [i for i in issues if i.startswith("draft:")][:2] or ["The evidence does not settle this reply."]
    return " ".join(parts)


def decision_dict(d: Decision) -> dict:
    data = asdict(d)
    data["label"] = d.label
    data["citations"] = d.citations()
    return data
