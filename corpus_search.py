"""Version-aware search over the Cedarline Reports corpus (Milestone 2B).

    python corpus_search.py query --release v1.9 --method keyword --text "Where do I download a report?"
    python corpus_search.py query --release v2.0 --method hybrid --plan pro --role guest --text "Can guests download?"
    python corpus_search.py benchmark --split development --method all
    python corpus_search.py benchmark --split held_out --method all

Everything runs locally: BM25 needs only the standard library, semantic and
hybrid need sentence-transformers and the all-MiniLM-L6-v2 weights (see
README). No API calls.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
from datetime import datetime
from pathlib import Path

from checker.corpus import DEFAULT_CORPUS_DIR, CorpusNotFound, load_corpus, load_replies
from checker.corpus_eval import SPLITS, format_reports, load_cases, run_benchmark
from checker.search import (
    DEFAULT_CACHE_DIR, DEFAULT_MODEL, METHODS, CorpusSearch, EmbedderUnavailable, EmbeddingCache,
    HashingEmbedder, SentenceTransformerEmbedder, permission_rows,
)

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


def _utf8_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def _make_search(args, corpus) -> CorpusSearch:
    if args.embedder == "hashing":
        embedder = HashingEmbedder()
    else:
        embedder = SentenceTransformerEmbedder(args.model)
    cache = EmbeddingCache(None if args.no_cache else args.cache_dir)
    return CorpusSearch(corpus, embedder=embedder, cache=cache)


def _load(args):
    corpus = load_corpus(args.corpus)
    n_ok = len(corpus.passages)
    print(f"Corpus: {corpus.root} | {corpus.documents} source files in manifest | "
          f"{n_ok}/{corpus.listed_passages} evidence passages indexed", file=sys.stderr)
    for p in corpus.problems:
        print(f"  SOURCE PROBLEM {p.path}: {p.reason}", file=sys.stderr)
    return corpus


def cmd_query(args) -> int:
    corpus = _load(args)
    search = _make_search(args, corpus)
    try:
        result = search.search(args.text, args.release, method=args.method, plan=args.plan, role=args.role, k=args.top)
    except EmbedderUnavailable as exc:
        print(f"{args.method} search unavailable: {exc}", file=sys.stderr)
        return 3
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    label = args.method + (" (hashing test substitute, not a semantic model)" if args.embedder == "hashing" and args.method != "keyword" else "")
    print(f"Query: {args.text}")
    print(f"Release {args.release} (effective {corpus.releases[args.release]}) | method {label} | "
          f"plan={result.scope.plan or 'unspecified'} role={result.scope.role or 'unspecified'} | "
          f"{result.candidates} passages after release and scope filters")
    print()
    if not result.hits:
        print("No matching passages.")
    for h in result.hits:
        p = h.passage
        print(f"{h.rank}. {p.evidence_id}   [{p.release}, effective {p.effective_date}, scope: {p.scope_label}]")
        print(f"   {p.location}   ({h.why}; score {h.score:.4f})")
        body = textwrap.indent(p.text, "   | ")
        print(body)
        print()
    if result.scope.role:
        rows = permission_rows(result.hits, result.scope.role)
        print(f"Permission rows that name role={result.scope.role} in these results:")
        if rows:
            for h in rows:
                f = h.passage.fields or {}
                print(f"  {h.passage.evidence_id}: {f.get('plan')} {f.get('role')} {f.get('action')} -> {f.get('access')}"
                      + (f" ({f.get('condition')})" if f.get("condition") else ""))
        else:
            print("  none")
        print("  Unscoped passages do not establish a role or plan permission.")
    if result.scope.plan is None and any(h.passage.plans for h in result.hits):
        print("Plan unspecified: rules for each plan are shown. The answer depends on the customer's plan.")
    return 0


def cmd_benchmark(args) -> int:
    corpus = _load(args)
    replies = load_replies(args.corpus)
    cases = load_cases(args.split, args.corpus)
    search = _make_search(args, corpus)
    methods = list(METHODS) if args.method == "all" else [args.method]

    reports, unmeasured = [], {}
    for method in methods:
        try:
            report = run_benchmark(search, cases, replies, method, split=args.split, k=args.top)
        except EmbedderUnavailable as exc:
            unmeasured[method] = str(exc)
            continue
        if args.embedder == "hashing" and method != "keyword":
            report.method = f"{method}*"
        reports.append(report)

    print(format_reports(reports, unmeasured, len(cases)))
    if args.embedder == "hashing" and any(m != "keyword" for m in methods):
        print("\n* hashing test substitute, not a semantic model. These are not semantic scores.")
    else:
        print(f"\nEmbedding model: {args.model} on CPU (local). Cache: "
              f"{'off' if args.no_cache else args.cache_dir} ({search.cache.hits} hits, {search.cache.misses} new embeddings).")
    if unmeasured:
        print("\n" + next(iter(unmeasured.values())))
    print("API spend: $0 (no network calls except a one-time model download if the weights are missing).")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "created": datetime.now().isoformat(timespec="seconds"),
            "split": args.split, "cases": len(cases), "top": args.top,
            "embedder": "hashing" if args.embedder == "hashing" else args.model,
            "reports": [r.to_dict() for r in reports],
            "unmeasured": unmeasured,
        }, indent=2), encoding="utf-8")
        print(f"Saved {out}")
    return 0


def main(argv=None) -> int:
    _utf8_stdout()
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--corpus", default=str(DEFAULT_CORPUS_DIR), help="corpus folder containing manifest.json")
    common.add_argument("--top", type=int, default=5, help="hits to return (default 5)")
    common.add_argument("--model", default=DEFAULT_MODEL, help="sentence-transformers model for semantic/hybrid")
    common.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR), help="embedding cache folder")
    common.add_argument("--no-cache", action="store_true", help="don't read or write the embedding cache")
    common.add_argument("--embedder", choices=("model", "hashing"), default="model", help=argparse.SUPPRESS)

    parser = argparse.ArgumentParser(description="Version-aware search over the Cedarline Reports corpus.")
    sub = parser.add_subparsers(dest="command", required=True)

    q = sub.add_parser("query", parents=[common], help="search one release")
    q.add_argument("--release", required=True, help="e.g. v1.8, v1.9, v2.0")
    q.add_argument("--method", choices=METHODS, default="keyword")
    q.add_argument("--text", required=True)
    q.add_argument("--plan", help="e.g. free, pro (omit to see every plan's rule)")
    q.add_argument("--role", help="e.g. guest, member, workspace_admin")
    q.set_defaults(func=cmd_query)

    b = sub.add_parser("benchmark", parents=[common], help="score evidence retrieval on a labeled split")
    b.add_argument("--split", choices=SPLITS, required=True)
    b.add_argument("--method", choices=METHODS + ("all",), default="all")
    b.add_argument("--out", help="also save the full results as JSON")
    b.set_defaults(func=cmd_benchmark)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except CorpusNotFound as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
