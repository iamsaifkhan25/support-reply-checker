"""Version-aware passage retrieval for the AI checker.

Each article version is split into passages and given stable IDs by
position: P1, P2, ... for the previous version and C1, C2, ... for the
current one. Retrieval runs on each version separately (BM25 over the same
stemmed content words the local checker uses), so the model always sees
evidence from both versions, labelled with the version it came from.

Passages are article lines (paragraphs). A very long line is split into
sentence groups so one passage never swamps the prompt.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .base import Article
from .local import STOPWORDS, _stem, _words

MAX_PASSAGE_CHARS = 500
PREVIOUS_PREFIX = "P"
CURRENT_PREFIX = "C"


@dataclass(frozen=True)
class IndexedPassage:
    id: str          # "P3" / "C3"
    version: str     # article version label, e.g. "v1.9"
    text: str
    position: int    # 1-based order in the article


def tokens(text: str) -> list[str]:
    return [_stem(w) for w in _words(text) if w not in STOPWORDS]


def _chunks(line: str) -> list[str]:
    if len(line) <= MAX_PASSAGE_CHARS:
        return [line]
    chunks, current = [], ""
    for sentence in re.split(r"(?<=[.!?])\s+", line):
        if current and len(current) + 1 + len(sentence) > MAX_PASSAGE_CHARS:
            chunks.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks


def index_article(article: Article, prefix: str) -> list[IndexedPassage]:
    passages: list[IndexedPassage] = []
    for line in article.text.splitlines():
        line = " ".join(line.split())
        if not line:
            continue
        for chunk in _chunks(line):
            n = len(passages) + 1
            passages.append(IndexedPassage(f"{prefix}{n}", article.version, chunk, n))
    return passages


def bm25_scores(docs: list[list[str]], query: str, k1: float = 1.2, b: float = 0.75) -> list[float]:
    """BM25 score of each tokenised doc for `query` (statistics from `docs` only)."""
    n_docs = len(docs)
    if not n_docs:
        return []
    avg_len = sum(len(d) for d in docs) / n_docs or 1.0
    df: Counter[str] = Counter()
    for d in docs:
        df.update(set(d))
    query_terms = set(tokens(query))

    def score(doc: list[str]) -> float:
        tf = Counter(doc)
        total = 0.0
        for term in query_terms:
            if term not in tf:
                continue
            idf = math.log(1 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            total += idf * tf[term] * (k1 + 1) / (tf[term] + k1 * (1 - b + b * len(doc) / avg_len))
        return total

    return [score(d) for d in docs]


def rank(texts: list[str], query: str, k1: float = 1.2, b: float = 0.75) -> list[tuple[int, float]]:
    """(index, score) for every text, best BM25 match first; ties keep input order."""
    scores = bm25_scores([tokens(t) for t in texts], query, k1, b)
    order = sorted(range(len(texts)), key=lambda i: (-scores[i], i))
    return [(i, scores[i]) for i in order]


def retrieve(passages: list[IndexedPassage], query: str, k: int, k1: float = 1.2, b: float = 0.75) -> list[IndexedPassage]:
    """Top-k passages for `query` by BM25, returned in article order.

    Always returns min(k, len(passages)) passages, so a short article is
    shown to the model in full and a long one is cut to its best matches.
    Use `rank()` when you need relevance order.
    """
    if k <= 0 or not passages:
        return []
    ranked = rank([p.text for p in passages], query, k1, b)
    keep = sorted(i for i, _ in ranked[:k])
    return [passages[i] for i in keep]
