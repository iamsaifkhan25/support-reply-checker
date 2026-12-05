"""Local, rule-based reply checker.

No model and no network: plain text search and comparison over the two
article versions. Everything it reports (passages, menu paths, suggested
wording) is taken from the article text passed in, so editing the article
changes the results.

The rules are conservative: when in doubt they say Needs review, never
Still correct. They don't understand meaning, so they can miss a real update
(reported as Needs review), but they should not confirm a wrong reply.

Rules
-----
0. Caveat words. A passage only confirms a reply if it doesn't add a
   negation ("no", "not", "never", "removed", ...) or a role/plan condition
   ("only", "admin", "guest", "Free", "Pro", "plan", ...) that the reply
   doesn't also contain. Otherwise -> Needs review.
1. Replies that contain a menu path ("Settings → Download report"):
   * any other word in the reply (e.g. "guests") never appears in
     the current article                                -> Needs review,
     no suggestion (a path fix can't make the rest true)
   * the same path appears in the current article       -> Still correct
   * the current article has a different path that ends
     in the same item (e.g. "... → Download report")    -> Update needed,
     with the old and new passages and the reply rewritten to the new path
   * the current article has several different paths
     for that item (e.g. one per plan)                  -> Needs review,
     unless the reply names the condition of the matching path
   * the current article has no path for that item      -> Needs review
   Only the path itself is compared, so rewording the sentence around an
   unchanged path can never produce "Update needed".
2. Other replies are treated as a claim. If one current passage contains
   every content word of the reply (and passes rule 0) -> Still correct. If
   a word (e.g. "guests") never appears in the current article, the article
   leaves that point unspecified -> Needs review.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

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

# "→", "->", "=>", "⇒", "›", "»" and ">" all separate menu steps.
ARROW = r"\s*(?:→|->|=>|⇒|›|»|>)\s*"
ARROW_RE = re.compile(ARROW)
CLAUSE_SPLIT_RE = re.compile(r"[.,;:!?\n()\"“”]+")

# Words that end a menu-path segment ("go to Settings", "Download report to export it").
PATH_BOUNDARY = {
    "a", "an", "and", "are", "at", "be", "button", "can", "choose", "click", "for", "from",
    "go", "head", "if", "in", "into", "is", "it", "link", "menu", "navigate", "on", "open",
    "option", "or", "page", "select", "tab", "tap", "that", "the", "then", "this", "to",
    "under", "use", "using", "via", "visit", "was", "when", "where", "which", "will",
    "with", "you", "your",
}

# Words ignored when comparing a claim with a passage. Negations are kept on purpose.
STOPWORDS = {
    "a", "about", "all", "an", "and", "any", "are", "as", "at", "be", "been", "by", "can",
    "could", "do", "does", "for", "from", "get", "go", "has", "have", "how", "i", "if", "in",
    "into", "is", "it", "its", "may", "might", "of", "on", "or", "our", "please", "should",
    "so", "that", "the", "their", "them", "then", "there", "these", "they", "this", "those",
    "to", "us", "was", "we", "were", "what", "when", "where", "which", "will", "with",
    "would", "you", "your", "too", "also", "just", "here", "now", "simply",
}

# Words that can reverse or narrow a statement. If a passage contains one the
# reply doesn't, the passage can't confirm the reply on word overlap alone.
NEGATION_WORDS = {
    "no", "not", "never", "cannot", "none", "nor", "without", "unavailable", "removed",
    "disabled", "prohibited", "unsupported", "deprecated", "discontinued", "blocked",
}
CONDITION_WORDS = {
    "only", "except", "unless", "if", "admin", "administrator", "owner", "member", "guest",
    "viewer", "editor", "free", "pro", "plus", "business", "enterprise", "plan", "role",
    "tier", "trial",
}


def _stem(word: str) -> str:
    if len(word) > 5 and word.endswith("ing"):
        return word[:-3]
    if len(word) > 4 and word.endswith("ed"):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _words(text: str) -> list[str]:
    text = text.lower().replace("n't", " not").replace("’", "'")
    return re.findall(r"[a-z0-9]+", text)


def content_terms(text: str) -> dict[str, str]:
    """Map stem -> first original word, for words that carry meaning."""
    terms: dict[str, str] = {}
    for word in _words(text):
        if word in STOPWORDS:
            continue
        terms.setdefault(_stem(word), word)
    return terms


_NEGATION_STEMS = {_stem(w) for w in NEGATION_WORDS}
_CONDITION_STEMS = {_stem(w) for w in CONDITION_WORDS}


def caveats(passage: str, reply: str) -> list[str]:
    """Negation/condition words in `passage` that `reply` doesn't contain."""
    reply_stems = {_stem(w) for w in _words(reply)}
    found: list[str] = []
    for word in _words(passage):
        stem = _stem(word)
        if stem in (_NEGATION_STEMS | _CONDITION_STEMS) and stem not in reply_stems and word not in found:
            found.append(word)
    return found


def has_condition(passage: str) -> bool:
    return any(_stem(w) in _CONDITION_STEMS for w in _words(passage))


def _quoted(words: list[str]) -> str:
    return ", ".join(f"“{w}”" for w in words)


def split_passages(text: str) -> list[str]:
    """Split an article into passages: one per sentence, line by line."""
    passages = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            sentence = sentence.strip()
            if sentence:
                passages.append(sentence)
    return passages


@dataclass(frozen=True)
class MenuPath:
    segments: tuple[str, ...]

    @property
    def key(self) -> tuple[str, ...]:
        return tuple(" ".join(s.lower().split()) for s in self.segments)

    @property
    def item(self) -> str:
        """The final step, e.g. 'download report'."""
        return self.key[-1]

    def display(self) -> str:
        return " → ".join(self.segments)

    def find_in(self, text: str) -> Optional[re.Match]:
        pattern = ARROW.join(r"\s+".join(map(re.escape, s.split())) for s in self.segments)
        return re.search(pattern, text, flags=re.IGNORECASE)


def _trailing_name(segment: str) -> str:
    words = segment.split()
    run: list[str] = []
    for word in reversed(words):
        if word.lower() in PATH_BOUNDARY:
            break
        run.insert(0, word)
    return " ".join(run)


def _leading_name(segment: str) -> str:
    run: list[str] = []
    for word in segment.split():
        if word.lower() in PATH_BOUNDARY:
            break
        run.append(word)
    return " ".join(run)


def extract_paths(text: str) -> list[MenuPath]:
    paths = []
    for clause in CLAUSE_SPLIT_RE.split(text):
        parts = ARROW_RE.split(clause)
        if len(parts) < 2:
            continue
        segments = [_trailing_name(parts[0])]
        segments += [" ".join(p.split()) for p in parts[1:-1]]
        segments.append(_leading_name(parts[-1]))
        if all(segments):
            paths.append(MenuPath(tuple(segments)))
    return paths


def without_paths(text: str) -> str:
    """`text` with its menu paths blanked out (menu names aren't audience words)."""
    for path in extract_paths(text):
        match = path.find_in(text)
        if match:
            text = text[: match.start()] + " " + text[match.end():]
    return text


def _paths_by_passage(article: Article) -> list[tuple[MenuPath, str]]:
    found = []
    for passage in split_passages(article.text):
        for path in extract_paths(passage):
            found.append((path, passage))
    return found


class LocalChecker(ReplyChecker):
    source = "Local check"

    def check(self, previous: Article, current: Article, replies: list[Reply]) -> list[CheckResult]:
        return [self.check_one(previous, current, reply) for reply in replies]

    def check_one(self, previous: Article, current: Article, reply: Reply) -> CheckResult:
        if extract_paths(reply.text):
            return self._check_paths(previous, current, reply)
        return self._check_claim(previous, current, reply)

    # ---- Rule 1: menu paths -------------------------------------------------

    def _check_paths(self, previous: Article, current: Article, reply: Reply) -> CheckResult:
        current_paths = _paths_by_passage(current)
        previous_paths = _paths_by_passage(previous)
        reply_paths = extract_paths(reply.text)

        suggestion = reply.text
        confirmed: list[tuple[MenuPath, str]] = []
        changed: list[dict] = []
        missing: list[MenuPath] = []
        unclear: list[tuple[MenuPath, str, list[str]]] = []   # path found, but with a caveat
        ambiguous: list[tuple[MenuPath, list[tuple[MenuPath, str]]]] = []  # several paths for the item

        for path in reply_paths:
            same_item = [p for p in current_paths if p[0].item == path.item]
            distinct = {p[0].key for p in same_item}
            exact = next((p for p in same_item if p[0].key == path.key), None)
            if exact:
                cav = caveats(without_paths(exact[1]), without_paths(reply.text))
                if cav:
                    unclear.append((path, exact[1], cav))
                elif len(distinct) > 1 and not has_condition(without_paths(exact[1])):
                    ambiguous.append((path, same_item))
                else:
                    confirmed.append(exact)
                continue
            if not same_item:
                missing.append(path)
                continue
            if len(distinct) > 1:
                ambiguous.append((path, same_item))
                continue
            new_path, new_passage = same_item[0]
            cav = caveats(without_paths(new_passage), without_paths(reply.text))
            if cav:
                unclear.append((path, new_passage, cav))
                continue
            new_text = new_path.find_in(new_passage).group(0)
            old_match = path.find_in(suggestion)
            if old_match:
                suggestion = suggestion[: old_match.start()] + new_text + suggestion[old_match.end():]
            old = next((p for p in previous_paths if p[0].key == path.key), None) or next(
                (p for p in previous_paths if p[0].item == path.item), None
            )
            changed.append(
                {
                    "reply_path": path.display(),
                    "new_path": new_path.display(),
                    "new_passage": new_passage,
                    "old_passage": old[1] if old else None,
                    "old_path": old[0].display() if old else None,
                }
            )

        # Words outside the menu path (e.g. "Guests can ...") must be in the article too.
        rest = without_paths(reply.text)
        rest_terms = content_terms(rest)
        article_terms = set(content_terms(current.text))
        absent = [word for stem, word in rest_terms.items() if stem not in article_terms]
        if absent:
            closest = self._closest_passage(current, rest)
            explanation = (
                f"{current.version} never mentions {_quoted(absent)}, so that part of the reply is "
                f"unspecified. A correct menu path doesn't make the rest of the reply correct; "
                f"check it before sending."
            )
            if changed:
                explanation += f" The menu path also changed: {current.version} says {changed[0]['new_path']}."
            return CheckResult(
                reply_id=reply.id,
                reply_text=reply.text,
                status=NEEDS_REVIEW,
                explanation=explanation,
                current_passage=Passage(current.version, closest) if closest else None,
                source=self.source,
                details={"passage_role": "closest", "unmentioned_terms": absent},
            )

        if unclear:
            path, passage, cav = unclear[0]
            return CheckResult(
                reply_id=reply.id,
                reply_text=reply.text,
                status=NEEDS_REVIEW,
                explanation=(
                    f"{current.version} ties this menu path to {_quoted(cav)}, which the reply "
                    f"doesn't mention. It may only apply to some customers, or not at all. "
                    f"Check before sending."
                ),
                current_passage=Passage(current.version, passage),
                source=self.source,
                details={"passage_role": "closest", "caveats": cav},
            )

        if ambiguous:
            path, options = ambiguous[0]
            listed = "; ".join(p[0].display() for p in options)
            return CheckResult(
                reply_id=reply.id,
                reply_text=reply.text,
                status=NEEDS_REVIEW,
                explanation=(
                    f"{current.version} gives more than one path ending in “{path.segments[-1]}” "
                    f"({listed}), and the reply doesn't say which case applies."
                ),
                current_passage=Passage(current.version, options[0][1]),
                source=self.source,
                details={"passage_role": "closest", "options": [p[1] for p in options]},
            )

        if missing:
            path = missing[0]
            closest = self._closest_passage(current, reply.text)
            return CheckResult(
                reply_id=reply.id,
                reply_text=reply.text,
                status=NEEDS_REVIEW,
                explanation=(
                    f"{current.version} has no menu path ending in “{path.segments[-1]}”, "
                    f"so it can't confirm “{path.display()}”. Check the product before sending."
                ),
                current_passage=Passage(current.version, closest) if closest else None,
                source=self.source,
                details={"passage_role": "closest", "unmatched_path": path.display()},
            )

        if changed:
            change = changed[0]
            if change["old_passage"] and change["old_path"] and change["old_path"] == change["reply_path"]:
                explanation = (
                    f"The menu path changed. {previous.version} says {change['old_path']}; "
                    f"{current.version} says {change['new_path']}."
                )
            else:
                explanation = (
                    f"{current.version} says {change['new_path']}, not {change['reply_path']}."
                )
            return CheckResult(
                reply_id=reply.id,
                reply_text=reply.text,
                status=UPDATE_NEEDED,
                explanation=explanation,
                current_passage=Passage(current.version, change["new_passage"]),
                previous_passage=(
                    Passage(previous.version, change["old_passage"]) if change["old_passage"] else None
                ),
                suggestion=suggestion,
                source=self.source,
                details={"passage_role": "confirms", "changes": changed},
            )

        path, passage = confirmed[0]
        return CheckResult(
            reply_id=reply.id,
            reply_text=reply.text,
            status=STILL_CORRECT,
            explanation=f"{current.version} still gives the path {path.display()}.",
            current_passage=Passage(current.version, passage),
            source=self.source,
            details={"passage_role": "confirms"},
        )

    # ---- Rule 2: plain claims -----------------------------------------------

    @staticmethod
    def _best_passage(article: Article, terms: set[str]) -> tuple[Optional[str], set[str]]:
        # Highest word overlap wins; on a tie, a full sentence beats a heading.
        best, best_score = None, (-1, False)
        for passage in split_passages(article.text):
            score = (len(terms & set(content_terms(passage))), passage.endswith((".", "!", "?")))
            if score > best_score:
                best, best_score = passage, score
        if best is None:
            return None, set(terms)
        return best, terms - set(content_terms(best))

    def _closest_passage(self, article: Article, text: str) -> Optional[str]:
        return self._best_passage(article, set(content_terms(text)))[0]

    def _check_claim(self, previous: Article, current: Article, reply: Reply) -> CheckResult:
        terms = content_terms(reply.text)
        if not terms:
            return CheckResult(
                reply_id=reply.id,
                reply_text=reply.text,
                status=NEEDS_REVIEW,
                explanation="This reply has no specific details the checker can compare with the article.",
                source=self.source,
            )

        passage, missing = self._best_passage(current, set(terms))
        cav = caveats(passage, reply.text) if passage and not missing else []
        if cav:
            prev, prev_missing = self._best_passage(previous, set(terms))
            prev_ok = prev is not None and not prev_missing and not caveats(prev, reply.text)
            explanation = (
                f"This passage in {current.version} uses the reply's words but adds {_quoted(cav)}, "
                f"which may reverse or limit what the reply says."
            )
            if prev_ok:
                explanation = f"{previous.version} confirmed the reply. " + explanation
            return CheckResult(
                reply_id=reply.id,
                reply_text=reply.text,
                status=NEEDS_REVIEW,
                explanation=explanation + " Check before sending.",
                current_passage=Passage(current.version, passage),
                previous_passage=Passage(previous.version, prev) if prev_ok else None,
                source=self.source,
                details={"passage_role": "closest", "caveats": cav},
            )
        if passage and not missing:
            return CheckResult(
                reply_id=reply.id,
                reply_text=reply.text,
                status=STILL_CORRECT,
                explanation=f"This passage in {current.version} confirms the reply.",
                current_passage=Passage(current.version, passage),
                source=self.source,
                details={"passage_role": "confirms"},
            )

        article_terms = set(content_terms(current.text))
        absent = [t for t in terms if t not in article_terms]
        claim = reply.text.strip().rstrip(".!")
        claim = claim[:1].lower() + claim[1:]

        if absent:
            words = [terms[t] for t in absent]
            quoted = ", ".join(f"“{w}”" for w in words)
            previous_terms = set(content_terms(previous.text))
            in_previous = [t for t in absent if t in previous_terms]
            previous_passage = None
            if in_previous:
                prev, _ = self._best_passage(previous, set(terms))
                previous_passage = Passage(previous.version, prev) if prev else None
                explanation = (
                    f"{previous.version} mentioned {quoted}, but {current.version} no longer does. "
                    f"Check whether it's still true that {claim}."
                )
            else:
                explanation = (
                    f"{current.version} never mentions {quoted}, so it leaves this unspecified: "
                    f"the article doesn't say whether {claim}."
                )
            return CheckResult(
                reply_id=reply.id,
                reply_text=reply.text,
                status=NEEDS_REVIEW,
                explanation=explanation,
                current_passage=Passage(current.version, passage) if passage else None,
                previous_passage=previous_passage,
                source=self.source,
                details={"passage_role": "closest", "unmentioned_terms": words},
            )

        return CheckResult(
            reply_id=reply.id,
            reply_text=reply.text,
            status=NEEDS_REVIEW,
            explanation=(
                f"{current.version} mentions each part of this reply, but no single passage "
                f"confirms that {claim}."
            ),
            current_passage=Passage(current.version, passage) if passage else None,
            source=self.source,
            details={"passage_role": "closest"},
        )
