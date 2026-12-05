"""Tests for the local checker and the local server.

Run from the project folder:  python -m unittest -v
"""

from __future__ import annotations

import json
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from checker import Article, LocalChecker, Reply
from checker.base import NEEDS_REVIEW, STILL_CORRECT, UPDATE_NEEDED

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CASES = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))["cases"]
SAMPLE = json.loads((ROOT / "data" / "sample.json").read_text(encoding="utf-8"))


def run_case(case: dict) -> dict:
    results = LocalChecker().check(
        Article(**case["previous"]),
        Article(**case["current"]),
        [Reply(**r) for r in case["replies"]],
    )
    return {r.reply_id: r for r in results}


class TestCaseFile(unittest.TestCase):
    """Every case in tests/cases.json produces exactly the expected results."""

    def test_cases(self):
        for case in CASES:
            results = run_case(case)
            for reply_id, exp in case["expected"].items():
                with self.subTest(case=case["name"], reply=reply_id):
                    r = results[reply_id]
                    self.assertEqual(r.status, exp["status"])
                    self.assertEqual(r.source, "Local check")
                    if "current_passage" in exp:
                        self.assertEqual(r.current_passage and r.current_passage.text, exp["current_passage"])
                    if "previous_passage" in exp:
                        self.assertEqual(r.previous_passage and r.previous_passage.text, exp["previous_passage"])
                    if "suggestion" in exp:
                        self.assertEqual(r.suggestion, exp["suggestion"])
                    for fragment in exp.get("explanation_contains", []):
                        self.assertIn(fragment, r.explanation)

    def test_sample_file_matches_first_case(self):
        """The data the page loads is the same data the first test case checks."""
        first = CASES[0]
        self.assertEqual(SAMPLE["previous"], first["previous"])
        self.assertEqual(SAMPLE["current"], first["current"])
        self.assertEqual(SAMPLE["replies"], first["replies"])


class TestThreeOutcomes(unittest.TestCase):
    """The three required outcomes on the sample data, spelled out."""

    @classmethod
    def setUpClass(cls):
        cls.r = run_case(SAMPLE)

    def test_menu_path_reply_needs_update(self):
        r = self.r["reply-1"]
        self.assertEqual(r.label, "Update needed")
        self.assertEqual(r.previous_passage.version, "v1.8")
        self.assertIn("Settings → Download report", r.previous_passage.text)
        self.assertEqual(r.current_passage.version, "v1.9")
        self.assertIn("Reports → Download report", r.current_passage.text)
        self.assertEqual(r.suggestion, "To download your report, go to Reports → Download report.")

    def test_csv_reply_still_correct(self):
        r = self.r["reply-2"]
        self.assertEqual(r.label, "Still correct")
        self.assertEqual(r.current_passage.text, "Reports can be downloaded as CSV.")
        self.assertIsNone(r.suggestion)

    def test_guest_reply_needs_review(self):
        r = self.r["reply-3"]
        self.assertEqual(r.label, "Needs review")
        self.assertIn("guests", r.explanation)
        self.assertIn("unspecified", r.explanation)
        self.assertIsNone(r.suggestion)


class TestDerivedFromArticle(unittest.TestCase):
    def test_any_new_menu_name_flows_into_passage_and_suggestion(self):
        for name in ["Analytics", "Insights", "Data exports", "Admin Console"]:
            with self.subTest(name=name):
                current = SAMPLE["current"]["text"].replace("Reports → Download", f"{name} → Download")
                r = run_case({**SAMPLE, "current": {"version": "v1.9", "text": current}})["reply-1"]
                self.assertEqual(r.status, UPDATE_NEEDED)
                self.assertIn(f"{name} → Download report", r.current_passage.text)
                self.assertEqual(r.suggestion, f"To download your report, go to {name} → Download report.")

    def test_three_step_path(self):
        prev = "To export, go to Settings → Data → Export report."
        cur = "To export, go to Reports → Exports → Export report."
        reply = "You can export it from Settings → Data → Export report."
        r = LocalChecker().check(Article("a", prev), Article("b", cur), [Reply("x", reply)])[0]
        self.assertEqual(r.status, UPDATE_NEEDED)
        self.assertEqual(r.suggestion, "You can export it from Reports → Exports → Export report.")

    def test_path_removed_from_article_needs_review(self):
        cur = SAMPLE["current"]["text"].replace("To download a report, go to Reports → Download report.\n", "")
        r = run_case({**SAMPLE, "current": {"version": "v1.9", "text": cur}})["reply-1"]
        self.assertEqual(r.status, NEEDS_REVIEW)

    def test_claim_dropped_from_article_needs_review(self):
        cur = SAMPLE["current"]["text"].replace("Reports can be downloaded as CSV.\n", "")
        r = run_case({**SAMPLE, "current": {"version": "v1.9", "text": cur}})["reply-2"]
        self.assertNotEqual(r.status, STILL_CORRECT)

    def test_format_not_in_article_needs_review(self):
        r = LocalChecker().check(
            Article(**SAMPLE["previous"]), Article(**SAMPLE["current"]),
            [Reply("x", "Reports can be downloaded as PDF.")],
        )[0]
        self.assertEqual(r.status, NEEDS_REVIEW)
        self.assertIn("“PDF”".lower(), r.explanation.lower())


class TestWordingOnlyEdits(unittest.TestCase):
    """Rewording around an unchanged menu path must never give 'Update needed'."""

    TEMPLATES = [
        "To download a report, go to {p} → Download report.",
        "Go to {p} → Download report.",
        "Head to {p} → Download report to get a copy of your report.",
        "Open {p} -> Download report and pick the report you need.",
        "You'll find it under {p} > Download report.",
        "Download reports from {p} → Download report, then choose CSV.",
        "Click {p} → Download report.",
        "Reports are downloaded from the {p} → Download report page.",
    ]

    def test_reworded_paths_never_need_update(self):
        for menu in ["Settings", "Reports", "Analytics"]:
            reply = Reply("r", f"To download your report, go to {menu} → Download report.")
            for before in self.TEMPLATES:
                for after in self.TEMPLATES:
                    prev = Article("old", "Download a report\n" + before.format(p=menu))
                    cur = Article("new", "Download a report\n" + after.format(p=menu) + "\nReports can be downloaded as CSV.")
                    with self.subTest(menu=menu, before=before, after=after):
                        r = LocalChecker().check(prev, cur, [reply])[0]
                        self.assertNotEqual(r.status, UPDATE_NEEDED)
                        self.assertEqual(r.status, STILL_CORRECT)


class TestServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import app

        cls.server = app.make_server(port=0)
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def get(self, path):
        with urllib.request.urlopen(self.base + path) as res:
            return res.status, res.headers.get("Content-Type"), res.read()

    def post(self, path, payload):
        req = urllib.request.Request(
            self.base + path, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(req) as res:
            return res.status, json.loads(res.read().decode("utf-8"))

    def test_page_and_assets_served(self):
        for path, ctype in [("/", "text/html"), ("/app.js", "javascript"), ("/style.css", "text/css")]:
            status, content_type, _ = self.get(path)
            self.assertEqual(status, 200)
            self.assertIn(ctype, content_type)

    def test_sample_endpoint(self):
        status, _, body = self.get("/api/sample")
        self.assertEqual(json.loads(body.decode("utf-8")), SAMPLE)

    def test_check_endpoint(self):
        status, data = self.post("/api/check", SAMPLE)
        self.assertEqual(status, 200)
        self.assertEqual(data["source"], "Local check")
        self.assertEqual(
            [(r["reply_id"], r["label"]) for r in data["results"]],
            [("reply-1", "Update needed"), ("reply-2", "Still correct"), ("reply-3", "Needs review")],
        )

    def test_bad_request(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.post("/api/check", {"replies": []})
        self.assertEqual(ctx.exception.code, 400)

    def test_no_files_outside_static(self):
        for path in ["/../app.py", "/%2e%2e/app.py", "/data/sample.json"]:
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                self.get(path)
            self.assertEqual(ctx.exception.code, 404)


if __name__ == "__main__":
    unittest.main()
