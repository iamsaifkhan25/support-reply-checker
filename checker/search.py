"""Version-aware search over the corpus: keyword, semantic and hybrid (Milestone 2B).

Order of operations for every query:

1. Keep only passages of the requested release (a v1.9 search never sees v2.0).
2. Keep passages compatible with the query's plan and role. A passage with no
   plan (or role) in its metadata is unscoped and stays. A passage scoped to a
   different plan or role is dropped.
3. Rank what is left:
   * keyword:  BM25 (checker/retrieval.py, the Milestone 2A baseline);
   * semantic: cosine similarity of local sentence embeddings;
   * hybrid:   reciprocal rank fusion (k=60) of the top 20 of each.
4. If the query leaves the plan open, any plan-scoped hit in the top k pulls in
   its sibling rules for the other plans (same document; for CSV rows also
   the same role, action and resource), so a later verifier sees the
   distinction instead of one plan's rule.

An unscoped passage is never treated as granting a role or plan permission:
`permission_rows()` returns only CSV rows that name the role explicitly.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Protocol, Sequence

from .corpus import Corpus, CorpusPassage
from .retrieval import rank as bm25_rank
from .retrieval import tokens

METHODS = ("keyword", "semantic", "hybrid")
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache" / "embeddings"
HYBRID_CANDIDATES = 20
RRF_K = 60

SETUP_HINT = (
    "Semantic search needs a local embedding model (free, CPU only, one-time download ~310 MB):\n"
    "  python -m pip install -r requirements-search.txt\n"
    "The first semantic run downloads sentence-transformers/all-MiniLM-L6-v2 (~91 MB) from Hugging Face\n"
    "into the Hugging Face cache; later runs work offline."
)


class EmbedderUnavailable(RuntimeError):
    pass


# --------------------------------------------------------------------- embedders

class Embedder(Protocol):
    name: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """One unit-length vector per text."""


def _unit(v: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in v))
    return [x / norm for x in v] if norm else v


class HashingEmbedder:
    """Deterministic stand-in for tests: hashed bag of stemmed content words.

    Not a semantic model. It lets the semantic and hybrid code paths run with
    no dependencies. Benchmark scores never come from it.
    """

    def __init__(self, dims: int = 256):
        self.dims = dims
        self.name = f"hashing-bow-{dims}"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out = []
        for text in texts:
            v = [0.0] * self.dims
            for t in tokens(text):
                h = int.from_bytes(hashlib.sha256(t.encode()).digest()[:4], "big")
                v[h % self.dims] += 1.0 if (h >> 31) & 1 else -1.0
            out.append(_unit(v))
        return out


class RecordedEmbedder:
    """Replays vectors recorded from a real model (tests/fixtures/), keyed like
    EmbeddingCache. Deterministic and offline; a text that wasn't recorded
    raises KeyError instead of being guessed."""

    def __init__(self, path: Path | str):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.model = data["model"]
        self.name = f"recorded:{self.model}"
        self.vectors: dict[str, list[float]] = data["vectors"]

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out = []
        for t in texts:
            key = EmbeddingCache.key(self.model, t)
            if key not in self.vectors:
                raise KeyError(f"No recorded embedding for {t[:60]!r}. Re-record: python -m tests.record_embeddings")
            out.append(self.vectors[key])
        return out


class SentenceTransformerEmbedder:
    """all-MiniLM-L6-v2 (or another sentence-transformers model) on CPU."""

    def __init__(self, model: str = DEFAULT_MODEL, device: str = "cpu"):
        self.name = model
        self.device = device
        self._model = None

    def _load(self):
        if self._model is not None:
            return self._model
        for var, value in (("TOKENIZERS_PARALLELISM", "false"), ("HF_HUB_DISABLE_SYMLINKS_WARNING", "1"),
                           ("HF_HUB_DISABLE_PROGRESS_BARS", "1"), ("TRANSFORMERS_VERBOSITY", "error")):
            os.environ.setdefault(var, value)
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbedderUnavailable(f"sentence-transformers is not installed.\n{SETUP_HINT}") from exc
        try:
            # Use the local copy when there is one, so later runs make no network calls.
            self._model = SentenceTransformer(self.name, device=self.device, local_files_only=True)
        except Exception:
            try:
                self._model = SentenceTransformer(self.name, device=self.device)  # one-time download
            except Exception as exc:
                raise EmbedderUnavailable(f"Could not load {self.name}: {exc}\n{SETUP_HINT}") from exc
        return self._model

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        model = self._load()
        vectors = model.encode(list(texts), batch_size=32, normalize_embeddings=True,
                               convert_to_numpy=True, show_progress_bar=False)
        return [[float(x) for x in v] for v in vectors]


class EmbeddingCache:
    """Embeddings on disk, one JSON file per model, keyed by sha256(model, text).

    Changing a source passage changes its key, so a stale vector is never
    reused; changing the model uses a different file and different keys.
    """

    def __init__(self, directory: Optional[Path | str] = DEFAULT_CACHE_DIR):
        self.directory = Path(directory) if directory is not None else None
        self._memory: dict[str, dict[str, list[float]]] = {}
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(model: str, text: str) -> str:
        return hashlib.sha256(f"{model}\x00{text}".encode("utf-8")).hexdigest()

    def _file(self, model: str) -> Optional[Path]:
        if self.directory is None:
            return None
        return self.directory / (re.sub(r"[^A-Za-z0-9._-]+", "__", model) + ".json")

    def _table(self, model: str) -> dict[str, list[float]]:
        if model not in self._memory:
            table: dict[str, list[float]] = {}
            f = self._file(model)
            if f is not None and f.is_file():
                try:
                    data = json.loads(f.read_text(encoding="utf-8"))
                    if data.get("model") == model:
                        table = data.get("vectors", {})
                except (OSError, ValueError):
                    table = {}
            self._memory[model] = table
        return self._memory[model]

    def embed(self, embedder: Embedder, texts: Sequence[str]) -> list[list[float]]:
        table = self._table(embedder.name)
        keys = [self.key(embedder.name, t) for t in texts]
        missing = sorted({k: t for k, t in zip(keys, texts) if k not in table}.items())
        self.hits += len(keys) - sum(1 for k in keys if k not in table)
        if missing:
            self.misses += len(missing)
            vectors = embedder.embed([t for _, t in missing])
            for (k, _), v in zip(missing, vectors):
                table[k] = v
            self._save(embedder.name, table)
        return [table[k] for k in keys]

    def _save(self, model: str, table: dict[str, list[float]]) -> None:
        f = self._file(model)
        if f is None:
            return
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps({"model": model, "vectors": table}), encoding="utf-8")
        tmp.replace(f)


# ------------------------------------------------------------------------ search

@dataclass(frozen=True)
class Scope:
    plan: Optional[str] = None
    role: Optional[str] = None

    def allows(self, p: CorpusPassage) -> bool:
        plan_ok = self.plan is None or p.plans is None or self.plan in p.plans
        role_ok = self.role is None or p.roles is None or self.role in p.roles
        return plan_ok and role_ok


@dataclass(frozen=True)
class Hit:
    passage: CorpusPassage
    rank: int                 # 1-based position in the returned list
    score: float              # method score (BM25, cosine, or RRF)
    why: str                  # e.g. "keyword #1, semantic #3" or "other-plan rule for ..."


@dataclass
class SearchResult:
    query: str
    release: str
    method: str
    scope: Scope
    hits: list[Hit]
    candidates: int           # passages left after the release and scope filters
    ranked: list[tuple[CorpusPassage, float, str]] = field(repr=False, default_factory=list)

    @property
    def ids(self) -> list[str]:
        return [h.passage.evidence_id for h in self.hits]


@dataclass(frozen=True)
class SearchConfig:
    include_title: bool = True
    include_heading: bool = True
    csv_metadata: bool = False
    k1: float = 1.2
    b: float = 0.75
    candidates: int = HYBRID_CANDIDATES
    rrf_k: int = RRF_K
    plan_variants: bool = True


def rrf_fuse(rankings: Sequence[Sequence[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Reciprocal rank fusion: score(d) = sum over rankings of 1 / (k + rank), rank 1-based.

    Ties are broken by the best rank in any list, then by first appearance.
    """
    scores: dict[str, float] = {}
    best: dict[str, int] = {}
    first: dict[str, int] = {}
    for ranking in rankings:
        for r, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + r)
            best[item] = min(best.get(item, r), r)
            first.setdefault(item, len(first))
    return sorted(scores.items(), key=lambda kv: (-kv[1], best[kv[0]], first[kv[0]]))


def _plan_siblings(p: CorpusPassage, pool: Sequence[CorpusPassage]) -> list[CorpusPassage]:
    """Rules for other plans that answer the same question as `p`."""
    if not p.plans:
        return []
    out = []
    for q in pool:
        if q is p or q.document_id != p.document_id or not q.plans or set(q.plans) & set(p.plans):
            continue
        if p.kind == "csv":
            same = all((p.fields or {}).get(c) == (q.fields or {}).get(c) for c in ("role", "action", "resource"))
        else:
            same = p.roles == q.roles
        if same:
            out.append(q)
    return out


def permission_rows(hits: Sequence[Hit], role: str) -> list[Hit]:
    """CSV permission rows among `hits` that name `role` explicitly.

    Unscoped passages and rows for other roles never count as evidence of what
    `role` may do.
    """
    return [h for h in hits if h.passage.kind == "csv" and h.passage.roles and role in h.passage.roles]


class CorpusSearch:
    def __init__(self, corpus: Corpus, embedder: Optional[Embedder] = None,
                 cache: Optional[EmbeddingCache] = None, config: SearchConfig = SearchConfig()):
        self.corpus = corpus
        self.embedder = embedder
        self.cache = cache if cache is not None else EmbeddingCache(None)
        self.config = config

    def _text(self, p: CorpusPassage) -> str:
        return p.search_text(self.config.include_title, self.config.include_heading, self.config.csv_metadata)

    def _pool(self, release: str, scope: Scope) -> list[CorpusPassage]:
        if release not in self.corpus.releases:
            raise ValueError(f"Unknown release {release!r}. Known: {', '.join(self.corpus.releases)}")
        return [p for p in self.corpus.passages if p.release == release and scope.allows(p)]

    def _keyword(self, pool, query) -> list[tuple[CorpusPassage, float, str]]:
        ranked = bm25_rank([self._text(p) for p in pool], query, self.config.k1, self.config.b)
        return [(pool[i], s, f"keyword #{n}") for n, (i, s) in enumerate((x for x in ranked if x[1] > 0), start=1)]

    def _semantic(self, pool, query) -> list[tuple[CorpusPassage, float, str]]:
        if self.embedder is None:
            raise EmbedderUnavailable(f"No embedding model configured.\n{SETUP_HINT}")
        vectors = self.cache.embed(self.embedder, [self._text(p) for p in pool] + [query])
        q = vectors[-1]
        sims = [sum(a * b for a, b in zip(v, q)) for v in vectors[:-1]]
        order = sorted(range(len(pool)), key=lambda i: (-sims[i], i))
        return [(pool[i], sims[i], f"semantic #{n}") for n, i in enumerate(order, start=1)]

    def _hybrid(self, pool, query) -> list[tuple[CorpusPassage, float, str]]:
        n = self.config.candidates
        kw = self._keyword(pool, query)[:n]
        sem = self._semantic(pool, query)[:n]
        by_id = {p.evidence_id: p for p, _, _ in kw + sem}
        kw_rank = {p.evidence_id: r for r, (p, _, _) in enumerate(kw, start=1)}
        sem_rank = {p.evidence_id: r for r, (p, _, _) in enumerate(sem, start=1)}
        fused = rrf_fuse([[p.evidence_id for p, _, _ in kw], [p.evidence_id for p, _, _ in sem]], self.config.rrf_k)
        out = []
        for eid, score in fused:
            parts = [f"keyword #{kw_rank[eid]}"] if eid in kw_rank else []
            parts += [f"semantic #{sem_rank[eid]}"] if eid in sem_rank else []
            out.append((by_id[eid], score, ", ".join(parts)))
        return out

    def search(self, query: str, release: str, method: str = "keyword", plan: Optional[str] = None,
               role: Optional[str] = None, k: int = 5) -> SearchResult:
        if method not in METHODS:
            raise ValueError(f"Unknown method {method!r}. Use one of: {', '.join(METHODS)}")
        scope = Scope(plan.lower() if plan else None, role.lower() if role else None)
        pool = self._pool(release, scope)
        ranked = {"keyword": self._keyword, "semantic": self._semantic, "hybrid": self._hybrid}[method](pool, query)

        if scope.plan is None and self.config.plan_variants:
            top = self._with_plan_variants(ranked, pool, k)
        else:
            top = ranked[:k]
        hits = [Hit(p, n, s, why) for n, (p, s, why) in enumerate(top, start=1)]
        return SearchResult(query, release, method, scope, hits, len(pool), ranked)

    def _with_plan_variants(self, ranked, pool, k):
        """Top k in rank order, where a plan-scoped rule always comes with the
        other plans' rules for the same thing, placed right after it. A rule
        whose group doesn't fit in the remaining slots is skipped rather than
        shown without its counterparts. A higher-ranked hit is never displaced."""
        score_of = {p.evidence_id: s for p, s, _ in ranked}
        final, seen = [], set()
        for p, s, why in ranked:
            if len(final) >= k:
                break
            if p.evidence_id in seen:
                continue
            group = [(p, s, why)] + [
                (q, score_of.get(q.evidence_id, 0.0), f"other-plan rule for {p.evidence_id}")
                for q in _plan_siblings(p, pool) if q.evidence_id not in seen
            ]
            if len(final) + len(group) > k:
                continue
            final.extend(group)
            seen.update(q.evidence_id for q, _, _ in group)
        return final
