"""Tests for Milestone 2B: corpus loading, version-aware search, the retrieval
benchmark and the corpus_search CLI.

No network and no model: the product cases replay real all-MiniLM-L6-v2
vectors recorded in tests/fixtures/minilm_recorded.json (RecordedEmbedder;
re-record with `python -m tests.record_embeddings`). Filter tests that need
arbitrary text use HashingEmbedder, a deterministic stand-in. To also run the
product cases with the live local model (already downloaded), set
CHECKER_REAL_EMBEDDINGS=1.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import corpus_search
from checker.corpus import DEFAULT_CORPUS_DIR, CorpusNotFound, load_corpus, load_replies
from checker.corpus_eval import load_cases, run_benchmark
from checker.retrieval import IndexedPassage, rank, retrieve
from checker.search import (
    METHODS, CorpusSearch, EmbeddingCache, HashingEmbedder, RecordedEmbedder, SentenceTransformerEmbedder,
    _plan_siblings, permission_rows, rrf_fuse,
)

HAS_PYPDF = importlib.util.find_spec("pypdf") is not None
CORPUS = load_corpus()
REPLIES = load_replies()
SEARCH = CorpusSearch(CORPUS, HashingEmbedder())
ALL_SEARCHES = [(m, SEARCH) for m in METHODS]
RECORDED = CorpusSearch(CORPUS, RecordedEmbedder(Path(__file__).resolve().parent / "fixtures" / "minilm_recorded.json"))


def ids(result):
    return [h.passage.evidence_id for h in result.hits]


class TestLoader(unittest.TestCase):
    def test_counts_and_no_problems(self):
        self.assertEqual(CORPUS.documents, 67)
        self.assertEqual(CORPUS.listed_passages, 157)
        if HAS_PYPDF:
            self.assertEqual(len(CORPUS.passages), 157)
            self.assertEqual(CORPUS.problems, [])
        else:  # without pypdf the guide is reported, and only its 2 passages are missing
            self.assertEqual(len(CORPUS.passages), 155)
            self.assertEqual([p.path for p in CORPUS.problems], ["sources/guides/v2.0/cedarline-admin-guide.pdf"])
        self.assertEqual(len({p.evidence_id for p in CORPUS.passages}), len(CORPUS.passages))

    def test_markdown_section_by_heading(self):
        p = CORPUS.by_id()["v1.9:download-report.menu"]
        self.assertEqual(p.text, "To download a saved report, go to Reports → Download report.")
        self.assertEqual(p.location, "sources/articles/v1.9/download-report.md § Find the download button")
        self.assertEqual((p.release, p.effective_date, p.plans, p.roles), ("v1.9", "2026-09-14", None, None))
        self.assertEqual(p.logical_key, "download-report.menu")

    def test_csv_row_keeps_plan_role_and_condition(self):
        p = CORPUS.by_id()["v2.0:permissions.pro_guest_download"]
        self.assertEqual(p.kind, "csv")
        self.assertEqual(p.row_id, "pro_guest_download")
        self.assertEqual((p.plans, p.roles), (("pro",), ("guest",)))
        self.assertEqual(p.fields["condition"], "The guest can download only a report explicitly shared with that guest.")
        for part in ("plan: pro", "role: guest", "action: download_report", "access: allowed",
                     "file_format: xlsx", "explicitly shared with that guest"):
            self.assertIn(part, p.text)
        self.assertIn("row pro_guest_download (line 9)", p.location)
        # Search text drops bookkeeping columns but keeps the meaning.
        st = p.search_text()
        self.assertNotIn("row id", st)
        self.assertIn("explicitly shared", st)

    @unittest.skipUnless(HAS_PYPDF, "pypdf not installed")
    def test_pdf_pages_keep_page_numbers(self):
        by = CORPUS.by_id()
        self.assertEqual(by["v2.0:admin-guide.readiness"].page, 1)
        retention = by["v2.0:admin-guide.retention"]
        self.assertEqual(retention.page, 2)
        self.assertIn("90 days", retention.text)
        self.assertEqual(retention.location, "sources/guides/v2.0/cedarline-admin-guide.pdf page 2")

    def test_evaluation_files_not_indexed(self):
        self.assertFalse(any(p.path.startswith("evaluation") for p in CORPUS.passages))
        labels = (DEFAULT_CORPUS_DIR / "evaluation" / "development.json").read_text(encoding="utf-8")
        example = json.loads(labels)["cases"][0]["example_corrected_reply"]
        self.assertFalse(any(example == p.text for p in CORPUS.passages))


class TestLoaderProblems(unittest.TestCase):
    def make_corpus(self, edit):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        manifest = json.loads((DEFAULT_CORPUS_DIR / "manifest.json").read_text(encoding="utf-8"))
        docs = [d for d in manifest["documents"] if d["revision_id"] in ("v1.9:download-report", "v1.9:permissions")]
        for d in docs:
            dest = tmp / d["path"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(DEFAULT_CORPUS_DIR / d["path"], dest)
        manifest["documents"] = docs
        edit(tmp, manifest)
        (tmp / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return load_corpus(tmp)

    def test_missing_manifest_names_exact_path(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        with self.assertRaises(CorpusNotFound) as ctx:
            load_corpus(tmp / "nowhere")
        self.assertIn(str((tmp / "nowhere" / "manifest.json").resolve()), str(ctx.exception))

    def test_missing_file_reported_by_name(self):
        c = self.make_corpus(lambda root, m: (root / "sources/articles/v1.9/download-report.md").unlink())
        self.assertEqual([(p.path, p.reason) for p in c.problems],
                         [("sources/articles/v1.9/download-report.md", "file is missing")])
        self.assertEqual({p.document_id for p in c.passages}, {"permissions"})

    def test_missing_heading_and_row_reported(self):
        def edit(root, m):
            f = root / "sources/articles/v1.9/download-report.md"
            f.write_text(f.read_text(encoding="utf-8").replace("## What is included", "## Renamed"), encoding="utf-8")
            m["documents"][1]["passages"][0]["locator"]["row_id"] = "no_such_row"
        c = self.make_corpus(edit)
        reasons = " ".join(p.reason for p in c.problems)
        self.assertIn("'What is included'", reasons)
        self.assertIn("'no_such_row'", reasons)
        self.assertNotIn("v1.9:download-report.contents", c.by_id())
        self.assertIn("v1.9:download-report.menu", c.by_id())

    def test_release_mismatch_not_indexed(self):
        def edit(root, m):
            f = root / "sources/articles/v1.9/download-report.md"
            f.write_text(f.read_text(encoding="utf-8").replace("· v1.9 ·", "· v2.0 ·"), encoding="utf-8")
        c = self.make_corpus(edit)
        self.assertIn("manifest says v1.9", c.problems[0].reason)
        self.assertNotIn("v1.9:download-report.menu", c.by_id())

    def test_unreadable_and_outside_paths(self):
        def edit(root, m):
            (root / "sources/permissions/v1.9/report-permissions.csv").write_bytes(b"\xff\xfe\x00bad")
            m["documents"].append(dict(m["documents"][0], path="evaluation/development.json", revision_id="x"))
            m["documents"].append(dict(m["documents"][0], path="../outside.md", revision_id="y"))
        c = self.make_corpus(edit)
        by_path = {p.path: p.reason for p in c.problems}
        self.assertTrue(by_path["sources/permissions/v1.9/report-permissions.csv"].startswith("unreadable"))
        self.assertIn("outside", by_path["evaluation/development.json"])
        self.assertIn("outside", by_path["../outside.md"])


class TestRetrieveUnchanged(unittest.TestCase):
    def test_retrieve_keeps_source_order_rank_gives_relevance(self):
        texts = ["Billing is managed by admins.", "Reports download as CSV.", "CSV CSV CSV download download."]
        passages = [IndexedPassage(f"C{i + 1}", "v", t, i + 1) for i, t in enumerate(texts)]
        ranked = rank(texts, "CSV download")
        self.assertEqual(ranked[0][0], 2)
        self.assertEqual([p.id for p in retrieve(passages, "CSV download", 2)], ["C2", "C3"])


class TestReleaseAndScopeFilters(unittest.TestCase):
    def test_release_filter_for_every_method_and_reply(self):
        for method, search in ALL_SEARCHES:
            for reply in REPLIES.values():
                for release in ("v1.8", "v1.9", "v2.0"):
                    r = search.search(reply["text"], release, method=method, k=10)
                    self.assertTrue(r.hits)
                    self.assertEqual({h.passage.release for h in r.hits}, {release}, (method, reply["id"]))

    def test_unknown_release(self):
        with self.assertRaises(ValueError):
            SEARCH.search("download", "v3.0")

    def test_scope_filter_keeps_compatible_and_unscoped(self):
        r = SEARCH.search("download report", "v2.0", plan="pro", role="guest", k=50)
        self.assertTrue(r.hits)
        for h in r.hits:
            p = h.passage
            self.assertTrue(p.plans is None or "pro" in p.plans, p.evidence_id)
            self.assertTrue(p.roles is None or "guest" in p.roles, p.evidence_id)
        self.assertIn("v2.0:download-report.menu", ids(r))          # unscoped stays
        self.assertNotIn("v2.0:permissions.pro_member_download", ids(r))

    def test_plan_left_open_shows_each_plans_rule(self):
        for method, search in ALL_SEARCHES:
            for reply in REPLIES.values():
                if reply["scope"]["plan"]:
                    continue
                r = search.search(reply["text"], "v2.0", method=method, role=reply["scope"]["role"])
                pool = [p for p in CORPUS.for_release("v2.0") if r.scope.allows(p)]
                for h in r.hits:
                    for sib in _plan_siblings(h.passage, pool):
                        self.assertIn(sib.evidence_id, ids(r), (method, reply["id"], h.passage.evidence_id))
                self.assertLessEqual(len(r.hits), 5)


class TestProductCases(unittest.TestCase):
    # Replays real all-MiniLM-L6-v2 vectors recorded in tests/fixtures (offline).
    # The hashing stand-in has no notion of meaning, so it only covers the filters.
    searches = [(m, RECORDED) for m in METHODS]

    def test_download_path_moved(self):
        for method, search in self.searches:
            old = search.search("Where do I download a report?", "v1.8", method=method)
            new = search.search("Where do I download a report?", "v1.9", method=method)
            self.assertIn("v1.8:download-report.menu", ids(old), method)
            self.assertIn("v1.9:download-report.menu", ids(new), method)
            by = CORPUS.by_id()
            self.assertIn("Settings → Download report", by["v1.8:download-report.menu"].text)
            self.assertIn("Reports → Download report", by["v1.9:download-report.menu"].text)

    def test_v19_guest_download_has_no_granting_evidence(self):
        text = REPLIES["R07"]["text"]
        for method, search in self.searches:
            r = search.search(text, "v1.9", method=method, role="guest")
            self.assertIn("v1.9:guest-sharing.downloads", ids(r), method)
            rows = permission_rows(r.hits, "guest")
            self.assertFalse(any(h.passage.fields["action"] == "download_report" for h in rows), method)
            for h in r.hits:   # nothing scoped to another role leaks in
                self.assertTrue(h.passage.roles is None or "guest" in h.passage.roles)
        # And no v1.9 source anywhere grants guests a download.
        self.assertFalse([p for p in CORPUS.for_release("v1.9") if p.kind == "csv"
                          and p.roles == ("guest",) and p.fields["action"] == "download_report"])

    def test_v20_guest_download_by_plan(self):
        q = "Can a guest download a report that was shared with them?"
        for method, search in self.searches:
            pro = search.search(q, "v2.0", method=method, plan="pro", role="guest")
            self.assertIn("v2.0:permissions.pro_guest_download", ids(pro), method)
            self.assertNotIn("v2.0:permissions.free_guest_download", ids(pro), method)
            row = CORPUS.by_id()["v2.0:permissions.pro_guest_download"]
            self.assertIn("explicitly shared", row.text)

            free = search.search(q, "v2.0", method=method, plan="free", role="guest")
            self.assertIn("v2.0:permissions.free_guest_download", ids(free), method)
            self.assertNotIn("v2.0:permissions.pro_guest_download", ids(free), method)
            self.assertEqual(CORPUS.by_id()["v2.0:permissions.free_guest_download"].fields["access"], "denied")

            open_plan = search.search(q, "v2.0", method=method, role="guest")
            self.assertIn("v2.0:permissions.pro_guest_download", ids(open_plan), method)
            self.assertIn("v2.0:permissions.free_guest_download", ids(open_plan), method)

    @unittest.skipUnless(HAS_PYPDF, "pypdf not installed")
    def test_v20_audit_retention_conflict(self):
        for method, search in self.searches:
            r = search.search("How long does the audit log keep events?", "v2.0", method=method, plan="pro")
            self.assertIn("v2.0:audit-log.retention", ids(r), method)
            self.assertIn("v2.0:admin-guide.retention", ids(r), method)
        by = CORPUS.by_id()
        self.assertIn("180 days", by["v2.0:audit-log.retention"].text)
        self.assertIn("90 days", by["v2.0:admin-guide.retention"].text)
        self.assertEqual(by["v2.0:admin-guide.retention"].page, 2)


@unittest.skipUnless(os.environ.get("CHECKER_REAL_EMBEDDINGS") == "1", "set CHECKER_REAL_EMBEDDINGS=1 to use the local model")
class TestProductCasesRealModel(TestProductCases):
    @classmethod
    def setUpClass(cls):
        s = CorpusSearch(CORPUS, SentenceTransformerEmbedder(), EmbeddingCache())
        cls.searches = [(m, s) for m in METHODS]


class TestRecordedEmbedder(unittest.TestCase):
    def test_unrecorded_text_raises(self):
        with self.assertRaises(KeyError):
            RECORDED.search("a query nobody recorded", "v1.9", method="semantic")


class TestFusionAndCache(unittest.TestCase):
    def test_rrf_k60(self):
        fused = dict(rrf_fuse([["a", "b", "c"], ["b", "d"]], k=60))
        self.assertAlmostEqual(fused["b"], 1 / 62 + 1 / 61)
        self.assertAlmostEqual(fused["a"], 1 / 61)
        self.assertAlmostEqual(fused["d"], 1 / 62)
        self.assertEqual(rrf_fuse([["a", "b", "c"], ["b", "d"]])[0][0], "b")

    def test_hybrid_uses_top_20_of_each(self):
        r = SEARCH.search("download report", "v2.0", method="hybrid", k=100)
        kw = [p.evidence_id for p, _, _ in SEARCH._keyword(SEARCH._pool("v2.0", r.scope), "download report")[:20]]
        sem = [p.evidence_id for p, _, _ in SEARCH._semantic(SEARCH._pool("v2.0", r.scope), "download report")[:20]]
        self.assertEqual({p.evidence_id for p, _, _ in r.ranked}, set(kw) | set(sem))

    def test_cache_keyed_by_model_and_text(self):
        class Counting(HashingEmbedder):
            calls = 0

            def embed(self, texts):
                Counting.calls += len(texts)
                return super().embed(texts)

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        e = Counting()
        EmbeddingCache(tmp).embed(e, ["alpha", "beta"])
        self.assertEqual(Counting.calls, 2)
        fresh = EmbeddingCache(tmp)                     # reloads from disk
        fresh.embed(e, ["alpha", "beta"])
        self.assertEqual(Counting.calls, 2)
        fresh.embed(e, ["alpha", "beta changed"])        # edited source text -> new key
        self.assertEqual(Counting.calls, 3)
        other = Counting(dims=64)                        # different model -> different file and keys
        EmbeddingCache(tmp).embed(other, ["alpha"])
        self.assertEqual(Counting.calls, 4)
        self.assertNotEqual(EmbeddingCache.key("m1", "t"), EmbeddingCache.key("m2", "t"))


class TestBenchmark(unittest.TestCase):
    def test_group_and_case_scoring(self):
        cases = [{
            "case_id": "t1", "reply_id": "R01", "previous_release": "v1.8", "current_release": "v1.9",
            "expected_claims": [
                {"required_current_evidence": [["v1.9:download-report.menu"], ["v1.9:api-errors.rate_limit", "v1.9:nope"]],
                 "required_previous_evidence": [["v1.8:download-report.menu"]]},
            ],
        }, {
            "case_id": "t2", "reply_id": "R02", "previous_release": "v1.9", "current_release": "v2.0",
            "expected_claims": [{"required_current_evidence": [], "required_previous_evidence": []}],
        }]
        r = run_benchmark(SEARCH, cases, REPLIES, "keyword")
        self.assertEqual(r.group_counts(), (2, 3))
        self.assertEqual(r.group_counts("previous"), (1, 1))
        self.assertEqual(r.check_counts(), (1, 2))
        self.assertEqual(r.case_counts(), (0, 1))       # t2 has no required evidence: not counted
        self.assertIn("v1.9:nope", r.unindexed)
        self.assertEqual(len(r.misses()), 1)

    def test_keyword_development_baseline(self):
        r = run_benchmark(SEARCH, load_cases("development"), REPLIES, "keyword", "development")
        self.assertEqual(r.group_counts(), (47, 49))
        self.assertEqual(r.case_counts(), (27, 29))
        self.assertEqual(r.unindexed, [] if HAS_PYPDF else r.unindexed)

    def test_splits_sizes(self):
        self.assertEqual(len(load_cases("development")), 35)
        self.assertEqual(len(load_cases("held_out")), 25)


class TestCLI(unittest.TestCase):
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = corpus_search.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_query(self):
        code, out, err = self.run_cli("query", "--release", "v1.9", "--method", "keyword",
                                      "--text", "Where do I download a report?")
        self.assertEqual(code, 0)
        self.assertIn("1. v1.9:download-report.menu", out)
        self.assertIn("Reports → Download report", out)
        self.assertIn("157/157" if HAS_PYPDF else "155/157", err)

    def test_query_role_reports_permission_rows(self):
        code, out, _ = self.run_cli("query", "--release", "v1.9", "--role", "guest",
                                    "--text", "Can guests download reports?")
        self.assertEqual(code, 0)
        self.assertIn("Permission rows that name role=guest", out)
        self.assertNotIn("download_report -> allowed", out)

    def test_benchmark_with_substitute_is_labeled(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        code, out, _ = self.run_cli("benchmark", "--split", "development", "--method", "all",
                                    "--embedder", "hashing", "--no-cache", "--out", str(tmp / "r.json"))
        self.assertEqual(code, 0)
        self.assertIn("semantic*", out)
        self.assertIn("not semantic scores", out)
        saved = json.loads((tmp / "r.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["embedder"], "hashing")
        self.assertEqual([r["method"] for r in saved["reports"]], ["keyword", "semantic*", "hybrid*"])

    def test_missing_corpus(self):
        code, _, err = self.run_cli("query", "--corpus", "no/such/dir", "--release", "v1.9", "--text", "x")
        self.assertEqual(code, 2)
        self.assertIn("manifest.json", err)


if __name__ == "__main__":
    unittest.main()
