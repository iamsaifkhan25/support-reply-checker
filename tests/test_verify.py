"""Tests for Milestone 3A: corpus claim verifier, OpenAI adapter, spend ledger and CLI.

Offline. The model is always a fake provider or a stubbed HTTP transport;
retrieval replays real all-MiniLM-L6-v2 vectors (tests/fixtures/). Nothing
here can reach the OpenAI API.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import verify_corpus
from checker.ai import DEFAULT_OPENAI_MODEL, ModelError, ModelResponse, OpenAIModel
from checker.base import NEEDS_REVIEW, STILL_CORRECT, UPDATE_NEEDED
from checker.budget import Price, SpendLedger, LedgerError, input_token_bound, price_for, usage_cost
from checker.corpus import load_corpus
from checker.corpus_eval import load_cases
from checker.corpus_verify import (
    CONFLICTING, DEPENDS_ON_AUDIENCE, NOT_ADDRESSED, PILOT_REPLY_IDS, SUPPORTED, UNVERIFIED, CaseInput,
    decide, load_case_inputs, make_request, parse_output, retrieve_evidence,
)
from checker.pilot import prepare, run_cost_summary, run_live
from checker.search import CorpusSearch, RecordedEmbedder
from checker.verify_eval import score

HERE = Path(__file__).resolve().parent
HAS_PYPDF = importlib.util.find_spec("pypdf") is not None
CORPUS = load_corpus()
CORPUS_IDS = {p.evidence_id for p in CORPUS.passages}
SEARCH = CorpusSearch(CORPUS, RecordedEmbedder(HERE / "fixtures" / "minilm_recorded.json"))
CASES = {c.reply_id: c for c in load_case_inputs()}
EVIDENCE = {rid: retrieve_evidence(SEARCH, c) for rid, c in CASES.items()}
PRICE = Price(0.10, 0.50, "test")

# Exact source text used in quotes.
MENU_V19 = "To download a saved report, go to Reports → Download report."
MENU_V18 = "To download a saved report, go to Settings → Download report."
CSV_V19 = "The standard report download is a CSV file."
PRO_GUEST_ROW = ("access: allowed; file_format: xlsx; condition: The guest can download only a report "
                 "explicitly shared with that guest.")
SCHED_ARTICLE = "On Pro, workspace admins can open Reports → Schedules to create a recurring export."
SCHED_NOTES = "On Pro, workspace admins now use Automations → Schedules to set up recurring exports."


def cite(eid, quote, stance="supports"):
    return {"evidence_id": eid, "quote": quote, "stance": stance}


def claim(span, verdict, *citations, text="c", reason="r"):
    return {"span": span, "claim": text, "verdict": verdict, "citations": list(citations), "reason": reason}


def answer(*claims, draft=""):
    return {"claims": list(claims), "corrected_reply": draft, "summary": "s"}


def verify(reply_id, data):
    return decide(CASES[reply_id], EVIDENCE[reply_id], parse_output(data), CORPUS_IDS)


class FakeProvider:
    """Stands in for OpenAIModel. Records every request; never touches the network."""

    def __init__(self, answers=None, usage=None, name="gpt-6-luna-fake"):
        self.name = name
        self.answers = answers or {}
        self.usage = usage if usage is not None else {"input_tokens": 1000, "output_tokens": 300}
        self.requests = []

    @property
    def calls(self):
        return len(self.requests)

    def complete(self, request):
        self.requests.append(request)
        a = self.answers.get(request.reply.id)
        if isinstance(a, Exception):
            raise a
        if a is None:
            raise ModelError("no fake answer", None)
        return ModelResponse(json.loads(json.dumps(a)), self.name, dict(self.usage))


# ------------------------------------------------------------------ inputs and retrieval

class TestInputsAndRetrieval(unittest.TestCase):
    def test_pilot_cases_and_scope(self):
        self.assertEqual(list(CASES), list(PILOT_REPLY_IDS))
        self.assertEqual((CASES["R07"].plan, CASES["R07"].role), (None, "guest"))
        self.assertEqual((CASES["R09"].plan, CASES["R09"].role), ("pro", "guest"))
        self.assertEqual((CASES["R03"].previous_release, CASES["R03"].current_release), ("v1.8", "v1.9"))

    def test_up_to_five_per_release_from_the_right_release(self):
        for rid, ev in EVIDENCE.items():
            c = CASES[rid]
            self.assertLessEqual(len(ev.previous), 5)
            self.assertLessEqual(len(ev.current), 5)
            self.assertTrue(all(p.release == c.previous_release for p in ev.previous), rid)
            self.assertTrue(all(p.release == c.current_release for p in ev.current), rid)
            self.assertEqual(ev.method, "semantic")

    def test_scope_used_for_retrieval_and_locations_kept(self):
        ev = EVIDENCE["R09"]
        ids = [p.evidence_id for p in ev.current]
        self.assertIn("v2.0:permissions.pro_guest_download", ids)
        self.assertNotIn("v2.0:permissions.free_guest_download", ids)  # Free rows are out of a Pro scope
        row = ev.by_id()["v2.0:permissions.pro_guest_download"]
        self.assertEqual(row.location, "sources/permissions/v2.0/report-permissions.csv row pro_guest_download (line 9)")

    def test_prompt_has_no_labels(self):
        labels = {c["reply_id"]: c for c in load_cases("development")}
        for rid, c in CASES.items():
            prompt = make_request(c, EVIDENCE[rid], CORPUS).prompt
            for word in ("expected", "example_corrected", "confirmed_stale", "tags", "required_current"):
                self.assertNotIn(word, prompt, rid)
            example = labels[rid].get("example_corrected_reply")
            if example and example != c.text:
                self.assertNotIn(example, prompt, rid)
            # only retrieved passages appear
            self.assertEqual(prompt.count("<passage "), len(EVIDENCE[rid].previous) + len(EVIDENCE[rid].current))
            self.assertIn(f"<saved_reply>{c.text}</saved_reply>", prompt)

    @unittest.skipUnless(HAS_PYPDF, "pypdf not installed")
    def test_pdf_page_location_reaches_the_prompt(self):
        adhoc = CaseInput("adhoc", "X", "How long does the audit log keep events?", "pro", None, "v1.9", "v2.0")
        ev = retrieve_evidence(SEARCH, adhoc)
        self.assertIn("v2.0:admin-guide.retention", [p.evidence_id for p in ev.current])
        self.assertIn('source="sources/guides/v2.0/cedarline-admin-guide.pdf page 2"', make_request(adhoc, ev).prompt)


# ------------------------------------------------------------------ decision rules

class TestR07OmittedGuestClaim(unittest.TestCase):
    """Main regression: a valid download-path quote must not confirm guest downloads."""

    def test_guest_claim_omitted(self):
        d = verify("R07", answer(
            claim("Reports → Download report", SUPPORTED, cite("v1.9:download-report.menu", MENU_V19)),
            draft="Guests can download reports from Reports → Download report.",
        ))
        self.assertEqual(d.status, NEEDS_REVIEW)
        self.assertTrue(d.claims[0]["citations"][0]["valid"])     # the quote itself is fine
        self.assertEqual(d.claims[0]["verdict"], SUPPORTED)
        self.assertIn("guest", d.omitted_terms)
        self.assertIsNone(d.draft)
        self.assertTrue(d.draft_withheld)

    def test_guest_claim_supported_only_by_the_path_quote(self):
        d = verify("R07", answer(
            claim("Guests can download reports from Reports → Download report.", SUPPORTED,
                  cite("v1.9:download-report.menu", MENU_V19)),
        ))
        self.assertEqual(d.status, NEEDS_REVIEW)
        self.assertEqual(d.claims[0]["verdict"], UNVERIFIED)
        self.assertIn("guest", " ".join(d.claims[0]["notes"]))

    def test_fake_model_uses_valid_guest_view_quote_to_support_downloads(self):
        provider = FakeProvider({"R07": answer(
            claim("Reports → Download report", SUPPORTED, cite("v1.9:download-report.menu", MENU_V19)),
            claim("Guests can download reports", SUPPORTED,
                  cite("v1.9:guest-sharing.viewing", "Guests can view reports explicitly shared with them.")),
            draft=CASES["R07"].text,
        )})
        response = provider.complete(make_request(CASES["R07"], EVIDENCE["R07"], CORPUS))
        d = verify("R07", response.data)
        self.assertEqual(d.omitted_terms, [])
        self.assertTrue(d.claims[1]["citations"][0]["valid"])  # genuine, retrieved, current quote
        self.assertEqual(d.status, NEEDS_REVIEW)
        self.assertEqual(d.claims[1]["verdict"], UNVERIFIED)
        self.assertIn("download", " ".join(d.claims[1]["notes"]))
        self.assertIsNone(d.draft)

    def test_guest_claim_not_addressed(self):
        d = verify("R07", answer(
            claim("Reports → Download report", SUPPORTED, cite("v1.9:download-report.menu", MENU_V19)),
            claim("Guests can download reports", NOT_ADDRESSED,
                  cite("v1.9:guest-sharing.downloads",
                       "Download permissions are tracked separately in the release's report permissions table.",
                       "context")),
        ))
        self.assertEqual(d.status, NEEDS_REVIEW)
        self.assertEqual(d.omitted_terms, [])
        self.assertIn("Guests can download reports", d.explanation)


class TestCitationChecks(unittest.TestCase):
    def test_invented_quote(self):
        d = verify("R01", answer(
            claim("go to Settings → Download report", "contradicted",
                  cite("v1.9:download-report.menu", "Download report now lives under Reports → Export center.",
                       "contradicts")),
            draft="To download your report, go to Reports → Download report.",
        ))
        self.assertEqual(d.status, NEEDS_REVIEW)
        self.assertEqual(d.claims[0]["citations"][0]["problem"], "quote_not_in_source")
        self.assertEqual(d.claims[0]["verdict"], UNVERIFIED)
        self.assertIsNone(d.draft)

    def test_wrong_release_citation(self):
        d = verify("R01", answer(
            claim("To download your report, go to Settings → Download report.", SUPPORTED,
                  cite("v1.8:download-report.menu", MENU_V18)),   # previous release cited as current support
        ))
        self.assertEqual(d.status, NEEDS_REVIEW)
        self.assertEqual(d.claims[0]["citations"][0]["problem"], "wrong_release")
        self.assertEqual(d.citations(), [])

    def test_previous_stance_must_cite_previous_release(self):
        d = verify("R01", answer(
            claim("To download your report, go to Settings → Download report.", "contradicted",
                  cite("v1.9:download-report.menu", MENU_V19, "contradicts"),
                  cite("v1.9:download-report.menu", MENU_V19, "previous")),
            draft="To download your report, go to Reports → Download report.",
        ))
        self.assertEqual(d.claims[0]["citations"][1]["problem"], "wrong_release")
        self.assertEqual(d.status, UPDATE_NEEDED)  # the bad extra citation is dropped, the valid one decides

    def test_unretrieved_and_unknown_ids(self):
        d = verify("R01", answer(
            claim("To download your report, go to Settings → Download report.", "contradicted",
                  cite("v1.9:audit-log.retention", "The audit log retains events.", "contradicts"),
                  cite("v1.9:made-up", MENU_V19, "contradicts")),
            draft="To download your report, go to Reports → Download report.",
        ))
        self.assertEqual([c["problem"] for c in d.claims[0]["citations"]], ["not_retrieved", "unknown_id"])
        self.assertEqual(d.status, NEEDS_REVIEW)

    def test_span_must_come_from_the_reply(self):
        d = verify("R01", answer(
            claim("Go to Settings and click Download", "contradicted",
                  cite("v1.9:download-report.menu", MENU_V19, "contradicts")),
            draft="To download your report, go to Reports → Download report.",
        ))
        self.assertEqual(d.status, NEEDS_REVIEW)
        self.assertEqual(d.claims[0]["verdict"], UNVERIFIED)


class TestConflictsAndScope(unittest.TestCase):
    def test_conflicting_sources_override_a_supported_verdict(self):
        d = verify("R11", answer(
            claim("As a workspace admin on Pro, use Reports → Schedules to set up a recurring export.", SUPPORTED,
                  cite("v2.0:schedule-reports.menu", SCHED_ARTICLE, "supports"),
                  cite("v2.0:release-notes.schedule", SCHED_NOTES, "contradicts")),
        ))
        self.assertEqual(d.status, NEEDS_REVIEW)
        self.assertEqual(d.claims[0]["verdict"], CONFLICTING)
        self.assertEqual({c["evidence_id"] for c in d.citations()},
                         {"v2.0:schedule-reports.menu", "v2.0:release-notes.schedule"})

    def test_conflicting_verdict_from_model(self):
        d = verify("R11", answer(
            claim("As a workspace admin on Pro, use Reports → Schedules to set up a recurring export.", CONFLICTING,
                  cite("v2.0:schedule-reports.menu", SCHED_ARTICLE, "context"),
                  cite("v2.0:release-notes.schedule", SCHED_NOTES, "context")),
            draft="As a workspace admin on Pro, use Automations → Schedules to set up a recurring export.",
        ))
        self.assertEqual(d.status, NEEDS_REVIEW)
        self.assertIsNone(d.draft)

    def test_plan_rule_cannot_settle_a_reply_with_no_plan(self):
        d = verify("R28", answer(
            claim("To export several reports, go to Settings → Export report.", "contradicted",
                  cite("v1.9:plan-export-paths.pro",
                       "Customers on Pro can open Reports → Export report to start a bulk export.", "contradicts")),
            draft="To export several reports, go to Reports → Export report.",
        ))
        self.assertEqual(d.status, NEEDS_REVIEW)
        self.assertEqual(d.claims[0]["verdict"], DEPENDS_ON_AUDIENCE)


class TestR03AndR09(unittest.TestCase):
    R03_CLAIMS = (
        claim("Go to Settings → Download report.", "contradicted",
              cite("v1.9:download-report.menu", MENU_V19, "contradicts"),
              cite("v1.8:download-report.menu", MENU_V18, "previous")),
        claim("The downloaded file is CSV.", SUPPORTED, cite("v1.9:export-formats.standard", CSV_V19)),
    )

    def test_r03_flags_the_menu_and_keeps_csv(self):
        d = verify("R03", answer(*self.R03_CLAIMS, draft="Go to Reports → Download report. The downloaded file is CSV."))
        self.assertEqual(d.status, UPDATE_NEEDED)
        self.assertEqual([c["verdict"] for c in d.claims], ["contradicted", SUPPORTED])
        self.assertEqual(d.draft, "Go to Reports → Download report. The downloaded file is CSV.")
        self.assertEqual({(c["evidence_id"], c["stance"]) for c in d.citations()}, {
            ("v1.9:download-report.menu", "contradicts"), ("v1.8:download-report.menu", "previous"),
            ("v1.9:export-formats.standard", "supports")})

    def test_r03_draft_that_drops_csv_is_withheld(self):
        d = verify("R03", answer(*self.R03_CLAIMS, draft="Go to Reports → Download report."))
        self.assertEqual(d.status, NEEDS_REVIEW)
        self.assertIsNone(d.draft)
        self.assertTrue(any("drops supported claim" in i for i in d.issues))

    def test_r09_cites_the_pro_guest_row_with_its_condition(self):
        d = verify("R09", answer(claim(
            "A Pro guest can download an Excel file for a report explicitly shared with them.", SUPPORTED,
            cite("v2.0:permissions.pro_guest_download", PRO_GUEST_ROW))))
        self.assertEqual(d.status, STILL_CORRECT)
        [c] = d.citations()
        self.assertEqual(c["evidence_id"], "v2.0:permissions.pro_guest_download")
        self.assertEqual(c["release"], "v2.0")
        self.assertIn("row pro_guest_download (line 9)", c["location"])
        self.assertIn("explicitly shared with that guest", c["quote"])

    def test_r09_quote_without_the_condition_is_not_enough(self):
        d = verify("R09", answer(claim(
            "A Pro guest can download an Excel file for a report explicitly shared with them.", SUPPORTED,
            cite("v2.0:permissions.pro_guest_download", "plan: pro; role: guest; action: download_report"))))
        self.assertEqual(d.status, NEEDS_REVIEW)
        self.assertEqual(d.claims[0]["citations"][0]["problem"], "condition_not_quoted")


# ------------------------------------------------------------------ budget and runner

class TestBudget(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ledger_path = Path(self.tmp.name) / "ledger.json"
        self.prepared = prepare([CASES["R09"], CASES["R03"], CASES["R07"]], SEARCH, CORPUS, "semantic", 5, PRICE)

    def tearDown(self):
        self.tmp.cleanup()

    def provider(self):
        return FakeProvider({"R09": answer(claim(
            "A Pro guest can download an Excel file for a report explicitly shared with them.", SUPPORTED,
            cite("v2.0:permissions.pro_guest_download", PRO_GUEST_ROW))),
            "R03": answer(*TestR03AndR09.R03_CLAIMS, draft="Go to Reports → Download report. The downloaded file is CSV."),
            "R07": answer(claim("Reports → Download report", SUPPORTED, cite("v1.9:download-report.menu", MENU_V19)))})

    def run_pilot(self, provider, budget, ledger=None):
        ledger = ledger or SpendLedger(self.ledger_path)
        out = io.StringIO()
        records = run_live(self.prepared, provider, ledger, budget, PRICE, CORPUS_IDS, run_id="t",
                           out_path=Path(self.tmp.name) / "run.json", log=lambda s: out.write(s + "\n"))
        return records, ledger

    def test_budget_rejection_makes_zero_provider_calls(self):
        ledger = SpendLedger(self.ledger_path)
        ledger.entries.append({"id": "old", "run_id": "earlier", "case_id": "x", "model": "m", "status": "reconciled",
                               "reserved_usd": 0.01, "actual_usd": 0.4995, "usage": {}, "note": ""})
        ledger.save()
        provider = self.provider()
        records, ledger = self.run_pilot(provider, 0.50, SpendLedger(self.ledger_path))
        self.assertEqual(provider.calls, 0)
        self.assertEqual(len(ledger.entries), 1)                      # nothing reserved
        self.assertTrue(all(r["status"] is None for r in records))
        self.assertIn("would exceed the $0.5000 cap", records[0]["not_run_reason"])
        saved = json.loads((Path(self.tmp.name) / "run.json").read_text(encoding="utf-8"))
        summary = saved["run_cost_summary"]
        self.assertEqual(summary["calls_sent"], 0)
        self.assertEqual(summary["usage_cost_usd"], 0)
        self.assertEqual(summary["pending_reservations_usd"], 0)
        self.assertAlmostEqual(summary["remaining_ledger_budget_usd"], 0.0005)

    def test_stops_mid_run_before_the_request_that_would_exceed(self):
        cap = self.prepared[0].reserve_usd + self.prepared[1].reserve_usd + 1e-9   # room for two reservations
        # Each call is billed (almost) its full reservation, so the third can't fit.
        provider = FakeProvider(self.provider().answers)
        provider.usage = {"input_tokens": min(p.input_token_bound for p in self.prepared),
                          "output_tokens": self.prepared[0].max_output_tokens}
        records, ledger = self.run_pilot(provider, cap)
        self.assertEqual(provider.calls, 2)
        self.assertIsNone(records[2]["status"])
        self.assertLessEqual(ledger.committed_usd(), cap)

    def test_reconcile_with_returned_usage(self):
        provider = self.provider()
        records, ledger = self.run_pilot(provider, 0.50)
        self.assertEqual(provider.calls, 3)
        expected = PRICE.cost(1000, 300)
        for e in ledger.entries:
            self.assertEqual(e["status"], SpendLedger.RECONCILED)
            self.assertAlmostEqual(e["actual_usd"], expected)
        self.assertAlmostEqual(SpendLedger(self.ledger_path).committed_usd(), 3 * expected)  # persisted
        self.assertEqual([r["status"] for r in records], [STILL_CORRECT, UPDATE_NEEDED, NEEDS_REVIEW])
        r = records[0]
        for key in ("case_id", "status", "citations", "model", "usage", "estimated_max_usd", "actual_usd", "latency_s"):
            self.assertIn(key, r)
        saved = json.loads((Path(self.tmp.name) / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(len(saved["records"]), 3)
        self.assertNotIn("OPENAI", json.dumps(saved))

    def test_unknown_usage_keeps_the_reservation(self):
        provider = FakeProvider({"R09": ModelError("timeout", None), "R03": ModelError("timeout", None),
                                 "R07": ModelError("timeout", None)})
        records, ledger = self.run_pilot(provider, 0.50)
        self.assertTrue(all(e["status"] == SpendLedger.UNKNOWN for e in ledger.entries))
        self.assertAlmostEqual(ledger.committed_usd(), sum(p.reserve_usd for p in self.prepared))
        self.assertTrue(all(r["status"] == NEEDS_REVIEW for r in records))

    def test_billed_failure_is_reconciled(self):
        usage = {"input_tokens": 500, "output_tokens": 4000}
        provider = FakeProvider({rid: ModelError("cut off", usage) for rid in ("R09", "R03", "R07")})
        records, ledger = self.run_pilot(provider, 0.50)
        self.assertTrue(all(e["status"] == SpendLedger.RECONCILED for e in ledger.entries))
        self.assertEqual(records[0]["status"], NEEDS_REVIEW)

    def test_run_summary_separates_usage_and_pending_from_earlier_runs(self):
        ledger = SpendLedger(self.ledger_path)
        ledger.entries.append({"id": "old", "run_id": "earlier", "status": "usage_unknown", "reserved_usd": 0.10})
        provider = self.provider()
        provider.answers["R03"] = ModelError("timeout", None)
        provider.answers["R07"] = ModelError("incomplete", provider.usage)
        records, ledger = self.run_pilot(provider, 0.50, ledger)
        saved = json.loads((Path(self.tmp.name) / "run.json").read_text(encoding="utf-8"))
        summary = saved["run_cost_summary"]
        self.assertEqual(summary, run_cost_summary(records, 0.50, ledger.committed_usd()))
        self.assertEqual(summary["calls_sent"], 3)
        self.assertAlmostEqual(summary["usage_cost_usd"], 2 * PRICE.cost(1000, 300))
        self.assertEqual(summary["pending_reservations"], 1)
        self.assertAlmostEqual(summary["pending_reservations_usd"], self.prepared[1].reserve_usd)
        self.assertAlmostEqual(summary["remaining_ledger_budget_usd"], 0.50 - ledger.committed_usd())

    def test_official_pricing_accounts_for_cached_input_and_reasoning_once(self):
        price = price_for("gpt-6-luna")
        self.assertIn("https://developers.openai.com/api/docs/models/gpt-6-luna", price.source)
        self.assertAlmostEqual(usage_cost(price, {"input_tokens": 1000, "cached_input_tokens": 800,
                                                "output_tokens": 300, "reasoning_tokens": 200}), 0.000178)
        self.assertAlmostEqual(usage_cost(price_for("custom", 1, 2),
                                         {"input_tokens": 1000, "cached_input_tokens": 800,
                                          "output_tokens": 300}), 0.0016)

    def test_reservation_is_on_disk_before_the_call(self):
        seen = []

        class Peek(FakeProvider):
            def complete(inner, request):
                seen.append(json.loads(self.ledger_path.read_text(encoding="utf-8"))["entries"][-1]["status"])
                return super().complete(request)

        self.run_pilot(Peek(self.provider().answers), 0.50)
        self.assertEqual(seen, ["reserved"] * 3)

    def test_unreadable_ledger_refuses(self):
        self.ledger_path.write_text("{not json", encoding="utf-8")
        with self.assertRaises(LedgerError):
            SpendLedger(self.ledger_path)

    def test_estimate_is_an_upper_bound_and_price_table(self):
        self.assertEqual(price_for("gpt-6-luna").input_per_mtok, 0.10)
        self.assertEqual(price_for("gpt-6-luna-2026-11-01").output_per_mtok, 0.50)
        self.assertIsNone(price_for("unknown-model"))
        self.assertEqual(price_for("unknown-model", 1, 2).input_per_mtok, 1)
        self.assertGreaterEqual(input_token_bound("→ abc"), len("→ abc") + 256)

    def test_scorer_reads_labels(self):
        records, _ = self.run_pilot(self.provider(), 0.50)
        s = score(records)
        self.assertEqual(s["ran"], 3)
        self.assertEqual(s["status_match"], 3)   # R09 still correct, R03 update needed, R07 needs review
        self.assertEqual(s["false_confirmations"], 0)


# ------------------------------------------------------------------ OpenAI adapter

def _ok_body(data, model="gpt-6-luna-2026-11-01", usage=None, status="completed"):
    return {"id": "resp_1", "status": status, "model": model,
            "output": [{"type": "reasoning", "summary": []},
                       {"type": "message", "content": [{"type": "output_text", "text": json.dumps(data)}]}],
            "usage": usage or {"input_tokens": 1200, "input_tokens_details": {"cached_tokens": 0},
                               "output_tokens": 350, "output_tokens_details": {"reasoning_tokens": 100}}}


class StubTransport:
    def __init__(self, status=200, body=None, raise_exc=None):
        self.status, self.body, self.raise_exc = status, body, raise_exc
        self.calls = []

    def __call__(self, url, headers, body, timeout):
        self.calls.append((url, headers, json.loads(body)))
        if self.raise_exc:
            raise self.raise_exc
        return self.status, json.dumps(self.body).encode()


class TestOpenAIModel(unittest.TestCase):
    def request(self):
        return make_request(CASES["R09"], EVIDENCE["R09"], CORPUS, max_output_tokens=4000)

    def test_request_shape_and_usage(self):
        t = StubTransport(body=_ok_body({"claims": []}))
        m = OpenAIModel(api_key="k", transport=t)
        r = m.complete(self.request())
        self.assertEqual(m.name, DEFAULT_OPENAI_MODEL)
        [(url, headers, body)] = t.calls
        self.assertEqual(url, "https://api.openai.com/v1/responses")
        self.assertEqual(headers["Authorization"], "Bearer k")
        self.assertEqual(body["model"], "gpt-6-luna")
        self.assertEqual(body["text"]["format"]["type"], "json_schema")
        self.assertTrue(body["text"]["format"]["strict"])
        self.assertEqual(body["max_output_tokens"], 4000)
        self.assertFalse(body["store"])
        self.assertNotIn("reasoning", body)
        self.assertEqual(r.usage, {"input_tokens": 1200, "output_tokens": 350, "cached_input_tokens": 0,
                                   "reasoning_tokens": 100})
        self.assertEqual(r.served_by, "gpt-6-luna-2026-11-01")

    def test_no_retry_on_errors(self):
        for t in (StubTransport(status=429, body={"error": {"message": "slow down"}}),
                  StubTransport(status=500, body={}),
                  StubTransport(raise_exc=TimeoutError())):
            m = OpenAIModel(api_key="k", transport=t)
            with self.assertRaises(ModelError) as cm:
                m.complete(self.request())
            self.assertEqual(len(t.calls), 1)
            self.assertIsNone(cm.exception.usage)

    def test_no_model_fallback(self):
        t = StubTransport(body=_ok_body({"claims": []}, model="gpt-6-sol"))
        with self.assertRaises(ModelError) as cm:
            OpenAIModel(api_key="k", transport=t).complete(self.request())
        self.assertIn("no model fallback", str(cm.exception))
        self.assertIsNotNone(cm.exception.usage)  # billed: the ledger can still reconcile

    def test_incomplete_answer_carries_usage(self):
        body = _ok_body({"claims": []}, status="incomplete")
        body["incomplete_details"] = {"reason": "max_output_tokens"}
        with self.assertRaises(ModelError) as cm:
            OpenAIModel(api_key="k", transport=StubTransport(body=body)).complete(self.request())
        self.assertEqual(cm.exception.usage["output_tokens"], 350)

    def test_refusal(self):
        body = _ok_body({})
        body["output"][1]["content"] = [{"type": "refusal", "refusal": "no"}]
        with self.assertRaises(ModelError):
            OpenAIModel(api_key="k", transport=StubTransport(body=body)).complete(self.request())

    def test_missing_key_sends_nothing(self):
        t = StubTransport(body=_ok_body({}))
        with self.assertRaises(ModelError):
            OpenAIModel(api_key="", transport=t).complete(self.request())
        self.assertEqual(t.calls, [])

    def test_real_http_path_against_local_mock(self):
        hits = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                hits.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                payload = json.dumps(_ok_body({"claims": [], "corrected_reply": "", "summary": ""})).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *a):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            m = OpenAIModel(api_key="k", base_url=f"http://127.0.0.1:{server.server_address[1]}/v1", timeout=5)
            r = m.complete(self.request())
        finally:
            server.shutdown()
            server.server_close()
        self.assertEqual(len(hits), 1)
        self.assertEqual(r.usage["input_tokens"], 1200)


# ------------------------------------------------------------------ CLI

class NoProvider:
    def __init__(self, *a, **k):
        raise AssertionError("a provider must not be created")


class TestCLI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ledger = str(Path(self.tmp.name) / "ledger.json")

    def tearDown(self):
        self.tmp.cleanup()

    def run_cli(self, *argv, env=None):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, env or {}, clear=False), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = verify_corpus.main(["--method", "keyword", "--ledger", self.ledger, *argv])
        return code, out.getvalue(), err.getvalue()

    def test_estimate_is_offline(self):
        with mock.patch.object(verify_corpus, "OpenAIModel", NoProvider):
            code, out, _ = self.run_cli("--estimate")
        self.assertEqual(code, 0)
        self.assertIn("ESTIMATE ONLY", out)
        self.assertIn("gpt-6-luna", out)
        for rid in PILOT_REPLY_IDS:
            self.assertIn(rid, out)
        self.assertIn("Conservative upper estimate for 10 request(s)", out)
        self.assertIn("API spend for this command: $0.00", out)
        self.assertFalse(Path(self.ledger).exists())

    def test_live_requires_budget(self):
        with mock.patch.object(verify_corpus, "OpenAIModel", NoProvider):
            code, _, err = self.run_cli("--live")
        self.assertEqual(code, 2)
        self.assertIn("--budget-usd", err)

    def test_live_without_key_sends_nothing(self):
        env = {k: v for k, v in os.environ.items() if k != "OPENAI_API_KEY"}
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(verify_corpus, "OpenAIModel", NoProvider):
            code, _, err = self.run_cli("--live", "--budget-usd", "0.50")
        self.assertEqual(code, 2)
        self.assertIn("OPENAI_API_KEY is not set", err)

    def test_live_budget_rejection_zero_calls(self):
        made = []

        def factory(*a, **k):
            p = FakeProvider()
            made.append(p)
            return p

        out_file = str(Path(self.tmp.name) / "run.json")
        with mock.patch.object(verify_corpus, "OpenAIModel", factory):
            code, out, _ = self.run_cli("--live", "--budget-usd", "0.001", "--out", out_file,
                                        env={"OPENAI_API_KEY": "sk-test-not-real"})
        self.assertEqual(code, 0)
        self.assertEqual(made[0].calls, 0)
        self.assertIn("Calls sent: 0", out)
        self.assertIn("STOP", out)
        self.assertNotIn("sk-test-not-real", out + Path(out_file).read_text(encoding="utf-8"))

    def test_live_runs_sequentially_with_fake_provider(self):
        made = []

        def factory(*a, **k):
            p = FakeProvider({"R09": answer(claim(
                "A Pro guest can download an Excel file for a report explicitly shared with them.", SUPPORTED,
                cite("v2.0:permissions.pro_guest_download", PRO_GUEST_ROW)))})
            made.append(p)
            return p

        out_file = str(Path(self.tmp.name) / "run.json")
        with mock.patch.object(verify_corpus, "OpenAIModel", factory):
            code, out, _ = self.run_cli("--live", "--budget-usd", "0.50", "--cases", "R09,R07", "--out", out_file,
                                        env={"OPENAI_API_KEY": "sk-test"})
        self.assertEqual(code, 0)
        self.assertEqual(made[0].calls, 2)
        self.assertIn("Still correct", out)
        self.assertIn("Status match", out)
        code, out, _ = self.run_cli("--score", out_file)
        self.assertEqual(code, 0)
        self.assertIn("check-r09", out)

    def test_scoring_is_offline_and_uses_records_for_historical_cost(self):
        # Pre-summary saved run, including one known cost and a timeout reservation.
        records = [
            {"case_id": "check-r09", "status": NEEDS_REVIEW, "actual_usd": 0.00025,
             "ledger_cost_usd": 0.00025, "usage": {"input_tokens": 1000, "output_tokens": 300}},
            {"case_id": "check-r07", "status": NEEDS_REVIEW, "actual_usd": None,
             "ledger_cost_usd": 0.0025, "estimated_max_usd": 0.0025},
            {"case_id": "check-r03", "status": None, "not_run_reason": "budget stop"},
        ]
        path = Path(self.tmp.name) / "historical.json"
        path.write_text(json.dumps({"records": records, "budget_usd": 0.50, "ledger_committed_usd": 0.10275,
                                    "run_cost_summary": {"calls_sent": 999, "usage_cost_usd": 999}}), encoding="utf-8")
        original = path.read_bytes()
        with mock.patch.object(verify_corpus, "OpenAIModel", NoProvider), \
                mock.patch.object(verify_corpus, "SpendLedger", NoProvider):
            code, out, _ = self.run_cli("--score", str(path))
        self.assertEqual(code, 0)
        self.assertIn("Calls sent (historical): 2", out)
        self.assertIn("Cost calculated from returned usage (historical): $0.00025000", out)
        self.assertIn("Pending reservations (historical): 1 ($0.00250000", out)
        self.assertIn("Remaining ledger budget (at save time): $0.39725000", out)
        self.assertIn("New API spend for this command: $0.00", out)
        self.assertEqual(path.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
