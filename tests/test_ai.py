"""Tests for the AI checker, retrieval, the compare command and AI mode in the server.

No network: every model call goes to FakeModel (recorded responses in
tests/fake_model_responses.json) or to a stub. Run: python -m unittest -v
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import compare
from checker import AIChecker, AIConfig, Article, CheckerRegistry, CheckerUnavailable, FakeModel, Reply
from checker.ai import OUTPUT_SCHEMA, AnthropicModel, ModelError, ModelRequest
from checker.base import NEEDS_REVIEW, STILL_CORRECT, UPDATE_NEEDED
from checker.evaluate import evaluate, fake_ai_factory, load_cases, load_fake_responses, local_factory, run_case
from checker.retrieval import index_article, retrieve

HERE = Path(__file__).resolve().parent
CASES = {c["id"]: c for c in load_cases()}
FAKE = load_fake_responses()
SAMPLE = json.loads((HERE.parent / "data" / "sample.json").read_text(encoding="utf-8"))
PREV, CUR = Article(**SAMPLE["previous"]), Article(**SAMPLE["current"])


def ai_results(case_id: str) -> dict:
    return run_case(fake_ai_factory(FAKE)(CASES[case_id]), CASES[case_id])


def claim(text="Reports can be downloaded as CSV.", verdict="supported", cur=("C4",), prev=("P4",), reason="r", applies_to="all users"):
    return {"claim": text, "applies_to": applies_to, "article_audience": "all users", "verdict": verdict,
            "current_evidence": list(cur), "previous_evidence": list(prev), "changed_from_previous": False, "reason": reason}


def answer(*claims, suggestion=""):
    return {"claims": list(claims), "summary": "s", "suggested_reply": suggestion}


def check_one(response, reply_text="Reports can be downloaded as CSV.", top_k=4, prev=PREV, cur=CUR):
    model = FakeModel({"r": response})
    result = AIChecker(model, top_k=top_k, max_workers=1).check(prev, cur, [Reply("r", reply_text)])[0]
    return result, model


class TestLabeledCasesWithFakeModel(unittest.TestCase):
    """Every labeled case, run through the full AI pipeline with recorded responses."""

    def test_status_matches_label(self):
        for cid, case in CASES.items():
            results = ai_results(cid)
            for rid, label in case["labels"].items():
                with self.subTest(case=cid, reply=rid):
                    r = results[rid]
                    self.assertEqual(r.status, label["status"], r.explanation)
                    self.assertEqual(r.source, "AI check")
                    if r.status == UPDATE_NEEDED:
                        self.assertTrue(r.suggestion)
                    else:
                        self.assertIsNone(r.suggestion)

    def test_cited_passages_are_real_text_from_the_right_version(self):
        for cid, case in CASES.items():
            prev_text = " ".join(case["previous"]["text"].split())
            cur_text = " ".join(case["current"]["text"].split())
            for rid, r in ai_results(cid).items():
                with self.subTest(case=cid, reply=rid):
                    self.assertEqual(r.details["citation_issues"], [])
                    for c in r.details["claims"]:
                        for p in c["current"]:
                            self.assertEqual(p["version"], case["current"]["version"])
                            self.assertTrue(p["id"].startswith("C"))
                            self.assertIn(p["text"], cur_text)
                        for p in c["previous"]:
                            self.assertEqual(p["version"], case["previous"]["version"])
                            self.assertTrue(p["id"].startswith("P"))
                            self.assertIn(p["text"], prev_text)
                    need = case["labels"][rid].get("must_cite_current")
                    if need:
                        cited = [p["text"] for c in r.details["claims"] for p in c["current"]]
                        self.assertTrue(any(need in t for t in cited), cited)

    def test_sample_three_outcomes(self):
        r = ai_results("sample")
        self.assertEqual(r["reply-1"].label, "Update needed")
        self.assertEqual(r["reply-1"].current_passage.id, "C3")
        self.assertEqual(r["reply-1"].previous_passage.id, "P3")
        self.assertIn("Settings", r["reply-1"].previous_passage.text)
        self.assertEqual(r["reply-1"].suggestion, "To download your report, go to Reports → Download report.")
        self.assertEqual(r["reply-2"].label, "Still correct")
        self.assertEqual(r["reply-3"].label, "Needs review")

    def test_menu_path_plus_unsupported_guest_claim(self):
        r = ai_results("guest-with-path")
        for rid in ("reply-1", "reply-2"):
            with self.subTest(reply=rid):
                self.assertEqual(r[rid].status, NEEDS_REVIEW)
                self.assertIsNone(r[rid].suggestion)
                # The recorded model offered a suggestion anyway; the checker must withhold it.
                self.assertTrue(r[rid].details["suggestion_withheld"])
                guest = [c for c in r[rid].details["claims"] if "Guests" in c["claim"]][0]
                self.assertEqual(guest["applies_to"], "guests")
                self.assertEqual(guest["verdict"], "not_addressed")
        self.assertIn("Guests can download reports", r["reply-1"].explanation)

    def test_csv_prohibited_flags_change_and_cites_new_passage(self):
        r = ai_results("csv-prohibited")["reply-1"]
        self.assertEqual(r.status, UPDATE_NEEDED)
        self.assertEqual(r.current_passage.version, "v2.0")
        self.assertIn("no longer be downloaded as CSV", r.current_passage.text)
        self.assertEqual(r.previous_passage.version, "v1.9")
        self.assertEqual(r.previous_passage.text, "Reports can be downloaded as CSV.")
        self.assertIn("Excel", r.suggestion)
        self.assertTrue(r.details["claims"][0]["changed_from_previous"])

    def test_plan_dependent_paths_need_review(self):
        r = ai_results("plan-dependent-paths")
        for rid in ("reply-1", "reply-2"):
            with self.subTest(reply=rid):
                self.assertEqual(r[rid].status, NEEDS_REVIEW)
                self.assertIsNone(r[rid].suggestion)
                c = r[rid].details["claims"][0]
                self.assertEqual(c["verdict"], "depends_on_audience")
                self.assertEqual(c["applies_to"], "unspecified")
                self.assertEqual({p["id"] for p in c["current"]}, {"C2", "C3"})
                self.assertIn("role or plan", r[rid].explanation)
        self.assertEqual(r["reply-3"].status, STILL_CORRECT)


class TestCitationAndStatusGuards(unittest.TestCase):
    """The checker, not the model, decides the status. These are model mistakes it must catch."""

    def test_previous_passage_cited_as_current_evidence(self):
        r, _ = check_one(answer(claim(cur=["P4"], prev=[])))
        self.assertEqual(r.status, NEEDS_REVIEW)
        self.assertEqual(r.details["citation_issues"][0]["problem"], "wrong_version")
        self.assertEqual(r.details["claims"][0]["current"], [])
        self.assertIn("cited no passage from v1.9", r.explanation)

    def test_current_passage_cited_as_previous_evidence_is_dropped(self):
        r, _ = check_one(answer(claim(cur=["C4"], prev=["C4"])))
        self.assertEqual(r.status, STILL_CORRECT)
        self.assertEqual(r.details["citation_issues"], [{"claim": 0, "field": "previous_evidence", "id": "C4", "problem": "wrong_version"}])
        self.assertIsNone(r.previous_passage)

    def test_unknown_id(self):
        r, _ = check_one(answer(claim(cur=["C99"])))
        self.assertEqual(r.status, NEEDS_REVIEW)
        self.assertEqual(r.details["citation_issues"][0]["problem"], "unknown_id")

    def test_passage_not_shown_to_model(self):
        r, model = check_one(answer(claim(cur=["C1"])), top_k=1)
        self.assertNotIn("C1", [p.id for p in model.requests[0].current_passages])
        self.assertEqual(r.details["citation_issues"][0]["problem"], "not_retrieved")
        self.assertEqual(r.status, NEEDS_REVIEW)

    def test_contradiction_without_corrected_reply(self):
        r, _ = check_one(answer(claim(verdict="contradicted", cur=["C3"], prev=["P3"])),
                         reply_text="Go to Settings → Download report.")
        self.assertEqual(r.status, NEEDS_REVIEW)
        self.assertIsNone(r.suggestion)
        self.assertIn("couldn't write a corrected reply", r.explanation)

    def test_suggestion_identical_to_reply_is_not_an_update(self):
        text = "Go to Settings → Download report."
        r, _ = check_one(answer(claim(verdict="contradicted", cur=["C3"]), suggestion=text), reply_text=text)
        self.assertEqual(r.status, NEEDS_REVIEW)

    def test_review_beats_update_and_withholds_suggestion(self):
        r, _ = check_one(answer(
            claim(verdict="contradicted", cur=["C3"]),
            claim("Guests can download reports.", "not_addressed", cur=[], applies_to="guests"),
            suggestion="Go to Reports → Download report. Guests can too.",
        ))
        self.assertEqual(r.status, NEEDS_REVIEW)
        self.assertIsNone(r.suggestion)
        self.assertTrue(r.details["suggestion_withheld"])

    def test_conflicting_needs_review(self):
        r, _ = check_one(answer(claim(verdict="conflicting", cur=["C3", "C4"])))
        self.assertEqual(r.status, NEEDS_REVIEW)
        self.assertIn("disagree", r.explanation)

    def test_every_claim_must_be_supported(self):
        r, _ = check_one(answer(claim(), claim("Large reports are instant.", "not_addressed", cur=["C5"])))
        self.assertEqual(r.status, NEEDS_REVIEW)
        r, _ = check_one(answer(claim(), claim("Reports come from Reports → Download report.", cur=["C3"])))
        self.assertEqual(r.status, STILL_CORRECT)
        self.assertIn("all 2 claims", r.explanation)

    def test_model_failure_is_never_a_confirmation(self):
        for bad in [ModelError("boom"), RuntimeError("socket closed"), {"claims": []},
                    {"claims": [dict(claim(), verdict="probably")]}, "not json", {"claims": "x"}]:
            with self.subTest(bad=repr(bad)[:40]):
                r, _ = check_one(bad if isinstance(bad, Exception) else (lambda req, b=bad: b))
                self.assertEqual(r.status, NEEDS_REVIEW)
                self.assertIsNone(r.suggestion)
                self.assertIn("nothing was verified", r.explanation)
                self.assertTrue(r.details["error"])

    def test_missing_recorded_response(self):
        r = AIChecker(FakeModel({}), max_workers=1).check(PREV, CUR, [Reply("x", "Hi")])[0]
        self.assertEqual(r.status, NEEDS_REVIEW)
        self.assertIn("No recorded response", r.explanation)


class TestRetrievalAndPrompt(unittest.TestCase):
    def test_ids_are_per_version_and_by_position(self):
        prev = index_article(PREV, "P")
        cur = index_article(CUR, "C")
        self.assertEqual([p.id for p in prev], ["P1", "P2", "P3", "P4", "P5"])
        self.assertEqual(cur[2].id, "C3")
        self.assertIn("Reports → Download report", cur[2].text)
        self.assertEqual({p.version for p in cur}, {"v1.9"})

    def test_top_k_picks_best_passages_from_a_longer_article(self):
        filler = [f"Section {i} explains workspace colours and themes." for i in range(20)]
        text = "\n".join(filler[:10] + ["Reports can no longer be downloaded as CSV."] + filler[10:] +
                         ["Use Reports → Download report to get a copy."])
        hits = retrieve(index_article(Article("v2", text), "C"), "Reports can be downloaded as CSV.", 2)
        self.assertEqual([h.text for h in hits], ["Reports can no longer be downloaded as CSV.",
                                                  "Use Reports → Download report to get a copy."])
        self.assertEqual([h.id for h in hits], ["C11", "C22"])  # article order, stable IDs

    def test_long_line_is_split(self):
        line = " ".join(f"Sentence number {i} is about reports." for i in range(40))
        passages = index_article(Article("v", line), "C")
        self.assertGreater(len(passages), 1)
        self.assertTrue(all(len(p.text) <= 500 for p in passages))

    def test_model_gets_both_versions_separately(self):
        _, model = check_one(answer(claim()))
        req = model.requests[0]
        self.assertTrue(req.previous_passages and all(p.id.startswith("P") and p.version == "v1.8" for p in req.previous_passages))
        self.assertTrue(req.current_passages and all(p.id.startswith("C") and p.version == "v1.9" for p in req.current_passages))
        self.assertIn('<previous_article version="v1.8">', req.prompt)
        self.assertIn('<current_article version="v1.9">', req.prompt)
        self.assertIn('<passage id="C3">To download a report, go to Reports → Download report.</passage>', req.prompt)
        self.assertIn("<saved_reply>Reports can be downloaded as CSV.</saved_reply>", req.prompt)
        self.assertIn("applies_to", req.system)
        self.assertIs(req.schema, OUTPUT_SCHEMA)


class StubSDKModel(AnthropicModel):
    """AnthropicModel with the network call replaced, to check request shape and parsing."""

    def __init__(self, response, **kw):
        super().__init__(**kw)
        self.response = response
        self.sent = None

    def send(self, kwargs):
        self.sent = kwargs
        return self.response


def sdk_response(text, stop_reason="end_turn", model="claude-opus-5-5"):
    return SimpleNamespace(stop_reason=stop_reason, model=model, content=[
        SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)])


class TestAnthropicModel(unittest.TestCase):
    def request(self):
        return ModelRequest(Reply("r", "x"), PREV, CUR, [], [], "SYS", "PROMPT", OUTPUT_SCHEMA)

    def test_request_shape(self):
        m = StubSDKModel(sdk_response(json.dumps(answer(claim()))), model="claude-opus-5-5", effort="high")
        out = m.complete(self.request())
        self.assertEqual(out.data["claims"][0]["verdict"], "supported")
        self.assertEqual(out.served_by, "claude-opus-5-5")
        k = m.sent
        self.assertEqual(k["model"], "claude-opus-5-5")
        self.assertEqual(k["system"], "SYS")
        self.assertEqual(k["messages"], [{"role": "user", "content": "PROMPT"}])
        self.assertEqual(k["output_config"]["effort"], "high")
        self.assertEqual(k["output_config"]["format"], {"type": "json_schema", "schema": OUTPUT_SCHEMA})
        self.assertEqual(k["fallbacks"], "default")
        self.assertEqual(k["betas"], ["server-side-fallback-2026-07-01"])
        self.assertNotIn("thinking", k)

    def test_fallbacks_can_be_turned_off(self):
        m = StubSDKModel(sdk_response("{}"), fallbacks=False)
        m.complete(self.request())
        self.assertNotIn("fallbacks", m.sent)
        self.assertNotIn("betas", m.sent)

    def test_served_by_fallback_model_is_reported(self):
        m = StubSDKModel(sdk_response("{}", model="claude-opus-5"))
        self.assertEqual(m.complete(self.request()).served_by, "claude-opus-5")

    def test_refusal_truncation_and_bad_json_raise(self):
        for resp in [sdk_response("", "refusal"), sdk_response('{"claims": [', "max_tokens"), sdk_response("nope")]:
            with self.subTest(stop=resp.stop_reason):
                with self.assertRaises(ModelError):
                    StubSDKModel(resp).complete(self.request())


@unittest.skipIf(importlib.util.find_spec("anthropic") is None, "anthropic SDK not installed (optional)")
class TestRealSDKAgainstLocalMock(unittest.TestCase):
    """The real SDK, pointed at a local HTTP server that imitates the Messages API.
    Checks that the SDK accepts our parameters and that we parse its response. No network."""

    def test_round_trip(self):
        import anthropic

        captured = {}
        body = json.dumps(answer(claim()))

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                captured["path"] = self.path
                captured["beta"] = self.headers.get("anthropic-beta")
                captured["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                out = json.dumps({
                    "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
                    "content": [{"type": "text", "text": body}], "stop_reason": "end_turn",
                    "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            client = anthropic.Anthropic(api_key="test", base_url=f"http://127.0.0.1:{srv.server_address[1]}", max_retries=0)
            r = AIChecker(AnthropicModel(client=client), max_workers=1).check(PREV, CUR, [Reply("r", "Reports can be downloaded as CSV.")])[0]
        finally:
            srv.shutdown()
            srv.server_close()
        self.assertEqual(r.status, STILL_CORRECT, r.explanation)
        self.assertEqual(r.details["served_by"], "claude-opus-5-5")
        self.assertTrue(captured["path"].startswith("/v1/messages"))
        self.assertIn("server-side-fallback-2026-07-01", captured["beta"])
        self.assertEqual(captured["body"]["fallbacks"], "default")
        self.assertEqual(captured["body"]["output_config"]["format"]["type"], "json_schema")


class TestConfigAndRegistry(unittest.TestCase):
    def test_from_env(self):
        c = AIConfig.from_env({"CHECKER_AI": "1", "CHECKER_MODEL": "claude-sonnet-5-5", "CHECKER_EFFORT": "medium",
                               "CHECKER_TOP_K": "6", "CHECKER_FALLBACKS": "0"})
        self.assertEqual((c.enabled, c.model, c.effort, c.top_k, c.fallbacks), (True, "claude-sonnet-5-5", "medium", 6, False))
        d = AIConfig.from_env({})
        self.assertEqual((d.enabled, d.model, d.effort, d.top_k, d.fallbacks), (False, "claude-opus-5-5", "high", 4, True))

    def test_ai_off_by_default(self):
        reg = CheckerRegistry(AIConfig())
        self.assertEqual(reg.default, "local")
        self.assertFalse(reg.options()[1]["available"])
        self.assertIn("--ai", reg.options()[1]["reason"])
        with self.assertRaises(CheckerUnavailable):
            reg.get("ai")

    def test_ai_with_injected_model(self):
        reg = CheckerRegistry(AIConfig(), ai_model=FakeModel({}))
        self.assertEqual(reg.default, "ai")
        self.assertIsInstance(reg.get("ai"), AIChecker)
        self.assertEqual(reg.get("local").source, "Local check")


class TestServerAIMode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import app

        cls.app = app
        fake = FakeModel(FAKE["sample"])
        cls.server = app.make_server(port=0, registry=CheckerRegistry(AIConfig(top_k=4), ai_model=fake))
        cls.off = app.make_server(port=0, registry=CheckerRegistry(AIConfig()))
        for s in (cls.server, cls.off):
            threading.Thread(target=s.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        for s in (cls.server, cls.off):
            s.shutdown()
            s.server_close()

    def call(self, server, path, payload=None):
        url = f"http://127.0.0.1:{server.server_address[1]}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as res:
            return json.loads(res.read().decode("utf-8"))

    def test_config(self):
        cfg = self.call(self.server, "/api/config")
        self.assertEqual(cfg["default"], "ai")
        self.assertEqual([c["id"] for c in cfg["checkers"]], ["local", "ai"])
        self.assertTrue(cfg["checkers"][1]["available"])
        off = self.call(self.off, "/api/config")
        self.assertEqual(off["default"], "local")
        self.assertFalse(off["checkers"][1]["available"])

    def test_ai_check_endpoint(self):
        data = self.call(self.server, "/api/check", {**SAMPLE, "checker": "ai"})
        self.assertEqual(data["source"], "AI check")
        self.assertEqual(data["model"], "fake-model")
        self.assertEqual([r["label"] for r in data["results"]], ["Update needed", "Still correct", "Needs review"])
        first = data["results"][0]
        self.assertEqual(first["current_passage"], {"version": "v1.9", "id": "C3",
                                                    "text": "To download a report, go to Reports → Download report."})
        self.assertEqual(first["details"]["claims"][0]["previous"][0]["id"], "P3")

    def test_local_still_selectable(self):
        data = self.call(self.server, "/api/check", {**SAMPLE, "checker": "local"})
        self.assertEqual(data["source"], "Local check")

    def test_ai_requested_but_off(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.call(self.off, "/api/check", {**SAMPLE, "checker": "ai"})
        self.assertEqual(ctx.exception.code, 400)
        with ctx.exception as err:
            self.assertIn("--ai", json.loads(err.read().decode("utf-8"))["error"])


class TestCompare(unittest.TestCase):
    def test_metrics(self):
        cases = list(CASES.values())
        local = evaluate("Local check", local_factory, cases).metrics()
        ai = evaluate("AI check (fake model)", fake_ai_factory(FAKE), cases).metrics()
        # The local rules are conservative: they may miss an update, never confirm a wrong reply.
        self.assertEqual(local["false_confirmations"], 0)
        self.assertEqual(local["wrong_version_shown"], 0)
        self.assertEqual(local["missed_updates"], 1)  # the CSV prohibition: local says Needs review
        self.assertEqual(ai["correct"], ai["replies"])
        for key in ("missed_updates", "false_confirmations", "wrong_version_shown", "wrong_version_attempted",
                    "missing_citations", "errors"):
            self.assertEqual(ai[key], 0, key)

    def test_wrong_version_is_counted(self):
        case = CASES["sample"]
        bad = {**FAKE["sample"], "reply-2": answer(claim(cur=["P4", "C4"]))}
        m = evaluate("x", fake_ai_factory({"sample": bad}), [case]).metrics()
        self.assertEqual(m["wrong_version_attempted"], 1)
        self.assertEqual(m["wrong_version_shown"], 0)

    def test_command_runs(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = compare.main([])
        text = out.getvalue()
        self.assertEqual(code, 0)
        for phrase in ("Missed updates", "False confirmations", "Wrong-version citations", "AI check (fake model)",
                       "csv-prohibited/reply-1"):
            self.assertIn(phrase, text)
        self.assertNotIn("LIVE MODEL RUN", text)


if __name__ == "__main__":
    unittest.main()
