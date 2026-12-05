"""Record real all-MiniLM-L6-v2 vectors for the offline tests.

    python -m tests.record_embeddings

Embeds every corpus passage (as the default SearchConfig indexes it), every
saved reply and the product-case queries, and writes
tests/fixtures/minilm_recorded.json. The tests replay these vectors with
RecordedEmbedder, so they need no model and no network. Re-run after
editing the corpus or the queries below.
"""

from __future__ import annotations

import json
from pathlib import Path

from checker.corpus import load_corpus, load_replies
from checker.search import DEFAULT_MODEL, EmbeddingCache, SearchConfig, SentenceTransformerEmbedder

OUT = Path(__file__).resolve().parent / "fixtures" / "minilm_recorded.json"
QUERIES = [
    "Where do I download a report?",
    "Can a guest download a report that was shared with them?",
    "How long does the audit log keep events?",
    "Can guests download reports?",
]


def main() -> None:
    cfg = SearchConfig()
    corpus = load_corpus()
    texts = [p.search_text(cfg.include_title, cfg.include_heading, cfg.csv_metadata) for p in corpus.passages]
    texts += [r["text"] for r in load_replies().values()] + QUERIES
    texts = sorted(set(texts))
    embedder = SentenceTransformerEmbedder(DEFAULT_MODEL)
    vectors = EmbeddingCache().embed(embedder, texts)
    data = {
        "model": DEFAULT_MODEL,
        "note": "Recorded from the real local model for offline tests. Not used for benchmark scores.",
        "vectors": {EmbeddingCache.key(DEFAULT_MODEL, t): [round(x, 5) for x in v] for t, v in zip(texts, vectors)},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(f"Recorded {len(texts)} vectors to {OUT}")


if __name__ == "__main__":
    main()
