# Support Reply Checker — Milestone 3A

A local page where a support lead checks whether saved customer replies still
match an updated Help Centre article, plus (Milestone 2B) a version-aware
search over the Cedarline Reports demo corpus. See
[Corpus search](#corpus-search-milestone-2b) below. Milestone 3A adds a budgeted
[claim verifier](#claim-verifier-milestone-3a) that uses an OpenAI model. Two checkers, chosen on the page:

* **Local check**: simple Python text rules, no model, no network. Always available.
  Conservative: when unsure it says *Needs review*, never *Still correct*.
* **AI check**: retrieves passages from the previous and current article
  versions separately, asks one configurable language model (Claude by default)
  to check every claim in the reply, then resolves the model's citations
  against the retrieved passages. Off unless you turn it on.

The app and tests need only Python 3.9+ (standard library). The AI check
also needs the `anthropic` package and an Anthropic API key.

## Run

```
python app.py
```

Open **http://127.0.0.1:8000**. If port 8000 is busy: `python app.py --port 8123`.

### Turn on the AI check

```
pip install -r requirements-ai.txt
set ANTHROPIC_API_KEY=sk-ant-...          (PowerShell: $env:ANTHROPIC_API_KEY="sk-ant-...")
python app.py --ai
```

Then pick **AI check** in the *Checker* menu next to *Check replies*. Each
reply is one billed API call. Options (flags or environment variables):

| Flag | Environment | Default | Meaning |
| --- | --- | --- | --- |
| `--ai` | `CHECKER_AI=1` | off | offer the AI check |
| `--model` | `CHECKER_MODEL` | `claude-opus-5-5` | model to use |
| `--effort` | `CHECKER_EFFORT` | `high` | `low` … `max` |
| | `CHECKER_TOP_K` | `4` | passages retrieved per article version |
| | `CHECKER_FALLBACKS=0` | on | server-side fallback if the model declines a request |

With fallbacks on, if the model declines, the API retries on its default
fallback model. The page shows which model actually answered.

## Test

```
python -m unittest -v
```

No network. AI tests use `FakeModel` with recorded responses
(`tests/fake_model_responses.json`). One test runs the real `anthropic` SDK
against a local mock server; it is skipped when the SDK isn't installed.

## Compare the two checkers

```
python compare.py            # Local check vs AI check (recorded responses), no network
python compare.py --live     # also runs the real model, reported in its own section
```

Scores both checkers on the labeled cases in `tests/cases.json` and reports
**missed updates**, **false confirmations** and **wrong-version citations**
(plus missing required citations and checks that failed to run). The default
AI column replays hand-written responses, so it tests retrieval, citation
handling and the status rules, not a model's judgement. `--live` calls the
model once per labeled reply and saves every result to `runs/live-<time>.json`.

## How the AI check decides

1. **Retrieve** (`checker/retrieval.py`): each article version is split into
   passages (lines), numbered `P1…` (previous) and `C1…` (current). BM25 picks
   the top `k` passages per version for the reply.
2. **Ask the model** (`checker/ai.py`): it gets the passages with IDs and the
   reply, and returns JSON (enforced by a schema). For each claim it gives who
   the reply says it applies to, who the article says, a verdict (supported,
   contradicted, not addressed, conflicting, or depends on role/plan), and the
   passage IDs it relies on.
3. **Resolve citations**: an ID only counts if it was retrieved and is from the
   right version (`C` as current evidence, `P` as previous). Others are dropped
   and listed on the page. A *supported* or *contradicted* claim with no valid
   current citation counts as unverified.
4. **Decide the status in code**, not in the model:
   * **Still correct**: every claim is supported by a cited current passage.
   * **Update needed**: every claim is supported or contradicted, at least one
     is contradicted with current evidence, and the model wrote a corrected reply.
   * **Needs review**: anything else, including missing evidence, conflicting
     passages, a role or plan the reply leaves open, a contradiction with no
     usable correction, or a failed model call. No suggestion is ever shown with
     Needs review, even if the model wrote one.

## How the local check works

`checker/local.py` splits each article into sentence-level passages, then:

| Reply contains | Current article | Result |
| --- | --- | --- |
| A menu path, e.g. `Settings → Download report` | Same path | Still correct |
| A menu path | A different path ending in the same item | Update needed: previous and current passages, plus the reply rewritten with the new path |
| A menu path | Several paths for that item (e.g. one per plan) | Needs review, unless the reply names the matching plan/role |
| A menu path | No path for that item | Needs review |
| A menu path plus other words (e.g. "Guests can…") | A word never appears | Needs review, no suggestion |
| A statement, e.g. "Reports can be downloaded as CSV." | One passage contains every content word | Still correct |
| A statement | A word (e.g. "guests") never appears | Needs review: the article leaves it unspecified |
| Either | The matching passage adds a negation ("no", "not", "removed"…) or a condition ("only", "admin", "Free", "Pro", "plan"…) the reply lacks | Needs review |

Only menu paths are compared for "Update needed", so rewording the sentence
around an unchanged path never triggers it. Arrows `→`, `->`, `>`, `»` all work.
The rules don't understand meaning. They can miss a real change (e.g. CSV
replaced by Excel shows as Needs review, not Update needed). That is why the
AI check exists.

## Corpus search (Milestone 2B)

Finds the evidence for a reply in one release of the Cedarline Reports demo
corpus (`data/cedarline_reports/`): Help Centre article sections, permissions
CSV rows and PDF admin-guide pages. Everything runs locally. **$0 API spend.**

### Setup (one time, free)

Keyword search needs only Python. Reading the PDF guide needs `pypdf`, and
semantic and hybrid search need `sentence-transformers` (with CPU `torch`):

```
python -m pip install -r requirements-search.txt
```

This downloads about 220 MB from PyPI. The first semantic or hybrid run then
downloads `sentence-transformers/all-MiniLM-L6-v2` (about 91 MB) into the
Hugging Face cache (`%USERPROFILE%\.cache\huggingface`). Later runs load it
from there with no network calls. Embeddings are cached in
`.cache/embeddings/`, keyed by model and passage text, so an edited passage or
a different model is re-embedded and nothing stale is reused. Without
`pypdf`, the guide is reported as unreadable and its two passages are left
out. Without `sentence-transformers`, semantic and hybrid are reported as
*unmeasured*, and keyword still works.

### Commands

```
python corpus_search.py query --release v1.9 --method keyword --text "Where do I download a report?"
python corpus_search.py query --release v2.0 --method hybrid --plan pro --role guest --text "Can a guest download a report that was shared with them?"
python corpus_search.py benchmark --split development --method all
python corpus_search.py benchmark --split held_out --method all
```

`query` takes `--method keyword|semantic|hybrid`, optional `--plan`
(`free`, `pro`) and `--role` (`member`, `workspace_admin`, `guest`), and
`--top N` (default 5). It prints each hit's evidence ID, release, effective
date, scope, source location (file § heading, CSV row and line, or PDF page)
and the source text. With `--role`, it also lists the permission rows in the
results that name that role. `benchmark` takes `--method all|keyword|semantic|hybrid`,
`--top N` and `--out file.json` to save every check. Every command first
prints how many manifest passages were indexed and names any missing or
unreadable source file.

### How it works

* **Loader** (`checker/corpus.py`) reads only the files listed in
  `manifest.json`. Markdown is split by the manifest's `##` headings. CSV rows
  are found by `row_id` and kept as `column: value` text, so plan, role,
  access and condition stay together. PDF pages are read with pypdf and keep
  their page number. Each passage keeps its evidence ID, logical key, release,
  effective date, plan/role scope and source text. A missing file, a missing
  heading/row/page, a release that disagrees with the manifest, or a path
  outside the sources (including `evaluation/`) is reported by filename and
  not indexed.
* **Search** (`checker/search.py`). It first keeps only the requested
  release, so a v1.9 search never sees v2.0. It then drops passages scoped to
  a different plan or role (unscoped passages stay). Only then does it rank:
  * keyword: BM25 from Milestone 2A (`checker/retrieval.py`). `retrieve()`
    still returns its picks in source order for the AI checker. The new
    `rank()` returns them in relevance order.
  * semantic: cosine similarity of all-MiniLM-L6-v2 embeddings on CPU.
  * hybrid: reciprocal rank fusion (k=60) of the top 20 of each, by rank.
  * If the query leaves the plan open, a plan-scoped rule in the top 5 always
    comes with the other plans' rules for the same thing (same CSV
    role/action/resource, or same article). A rule is skipped rather than shown
    without its counterparts.
  * An unscoped passage never counts as a permission. Only CSV rows that name
    the role do.
* **Benchmark** (`checker/corpus_eval.py`). For each labeled case, the saved
  reply's text and plan/role are the query. It is searched in the case's
  current release and in its previous release, and each search is scored
  against that release's own labeled evidence. A group is satisfied when any
  of its IDs is in the top 5. A case is fully covered when every required
  group for both releases is satisfied (cases with no required evidence are
  not counted). Labels are read only by the scorer.

### Measured retrieval (all-MiniLM-L6-v2 run locally on CPU, 2026-12-02, top 5)

| Split | Method | Evidence groups | Full cases |
| --- | --- | --- | --- |
| development (35 cases, 29 scored) | keyword | 47/49 (95.9%) | 27/29 (93.1%) |
| | semantic | 49/49 (100%) | 29/29 (100%) |
| | hybrid | 48/49 (98.0%) | 28/29 (96.6%) |
| held_out (25 cases, 22 scored) | keyword | 34/34 (100%) | 22/22 (100%) |
| | semantic | 34/34 (100%) | 22/22 (100%) |
| | hybrid | 34/34 (100%) | 22/22 (100%) |

The held-out split doesn't separate the methods at top 5. At `--top 1`,
semantic covers 31/34 held-out groups and keyword and hybrid cover 30/34. A
two-source conflict case can never be fully covered at top 1.

Tuning on development only: including the document title and heading in
the indexed text, leaving the CSV bookkeeping columns (row_id, release,
effective date) out of it, and adding the other plans' rules all tied for the
best score. Dropping both title and heading cost semantic one group. The
defaults are the best setting. RRF k=60 and 20 candidates were fixed, not
tuned. The held-out numbers come from one run after that.

### Tests

`python -m unittest -v` runs the corpus tests offline with no model. Semantic
and hybrid product cases replay real all-MiniLM-L6-v2 vectors recorded in
`tests/fixtures/minilm_recorded.json` (re-record with
`python -m tests.record_embeddings`). Filter tests use `HashingEmbedder`, a
deterministic stand-in that is not a semantic model and never produces
benchmark scores. To also run the product cases against the live local model:

```
$env:CHECKER_REAL_EMBEDDINGS="1"; python -m unittest tests.test_corpus
```

## Claim verifier (Milestone 3A)

`verify_corpus.py` takes a saved Cedarline reply and retrieves evidence from
its previous and current release. One OpenAI model checks each claim. Python
code checks every citation and decides a status a support lead can review.
The paid pilot runs only when you start it with `--live`.

### Setup

No new package is needed. The OpenAI adapter uses Python's standard library.
Retrieval uses the Milestone 2B semantic search (`requirements-search.txt`,
already installed). For the live run, put your key in the environment of the
shell you run it from. It is never written to a file:

```
$env:OPENAI_API_KEY = "sk-..."        # PowerShell, this window only
set OPENAI_API_KEY=sk-...             # cmd
```

### Commands

```
python verify_corpus.py --estimate                        # offline: cases, model, upper cost bound
python verify_corpus.py --estimate --budget-usd 0.50      # ... and whether it fits the cap
python verify_corpus.py --live --budget-usd 0.50          # paid pilot: 10 requests at most
python verify_corpus.py --score runs/verify-<run id>.json # offline: re-score a saved run
```

The pilot uses these 10 development replies: R01, R03, R04, R07, R09, R11,
R22, R28, R32 and R35. The 25 held-out cases are reserved for the final
evaluation and are never used here. Options include `--cases R01,R07`,
`--model` (default `gpt-6-luna`, or set `CHECKER_OPENAI_MODEL`),
`--method semantic|keyword|hybrid` (default `semantic`),
`--top 5`, `--max-output-tokens 4000`, `--max-input-tokens 16000`,
`--reasoning-effort` (sent only if given),
`--price-input-per-mtok` / `--price-output-per-mtok`, `--ledger` and `--out`.

### What `--live` does

* It reads `OPENAI_API_KEY` from the environment. Without the key, nothing is sent.
* It prints the same estimate as `--estimate` first.
* It sends replies **one at a time**, with **at most one request per reply**.
  There are **no automatic retries** and **no model fallback**. If an answer
  comes back from a model other than the one requested, it's rejected (dated
  snapshots such as `gpt-6-luna-2026-…` are accepted). Requests use the
  Responses API with a strict JSON schema and `store: false`.
* **Spend ledger** (`runs/spend-ledger.json`, shared by every run). Before each
  request, the run reserves that request's estimated maximum. The reservation
  is written to disk before anything is sent. After the call, the entry is
  reconciled to the cost of the returned token usage. If usage is unknown
  (timeout, network error), the reservation stays as spend. The cap is
  checked against the **whole ledger**, so running the pilot twice with
  `--budget-usd 0.50` can't spend more than $0.50 in total. The run stops
  before any request that would go over the cap and sends nothing after that
  point.
* **Run file** (`runs/verify-<run id>.json`). Each case gets a record with
  the case ID, status, verified citations, every claim with any rejected
  citations and the reason, model and `served_by`, token usage, estimated
  maximum cost, actual cost, latency, retrieval method and retrieved IDs,
  the prompt hash, the evidence revision hash and the raw model output. The
  run ends with a score against the development labels and a **Run cost
  summary**, also saved as `run_cost_summary` in JSON: calls sent, cost
  calculated from returned usage, pending reservation count and dollars,
  and remaining budget across the whole ledger. Run totals come from that
  run's records, including billed failures; skipped cases add no calls or
  cost. Pending reservations remain separate from usage-based cost.
* `--score` sends no requests and prints **$0.00 in new API spend**. Its
  original calls, usage cost and pending reservations are labeled
  **historical**, and its remaining ledger budget is the snapshot at save
  time. Scoring reads the saved records without changing the run or ledger.
* `runs/` and `.env*` are in `.gitignore`.

### Cost estimate

The estimate is an upper bound, not an average. Input tokens are capped at
the UTF-8 byte count of the instructions, prompt and schema plus 256, since
a token always covers at least one byte. Output tokens are capped at
`--max-output-tokens`, which also bounds reasoning tokens. The current
`--estimate` output for the 10-case pilot is about 6,200–7,100 input tokens
and at most 4,000 output tokens per request, or **at most $0.0027 per reply
and $0.0266 for all 10**.

Standard text-token prices are $0.10 per 1M input tokens, $0.01 per 1M
cached input tokens and $0.50 per 1M output tokens, verified on 2026-12-06
against the official [OpenAI GPT-6 Luna model page](https://developers.openai.com/api/docs/models/gpt-6-luna).
Reservations use the full input rate; usage-based cost discounts returned
cached input tokens and counts reasoning tokens once within output tokens.
The pilot's input cap is below the model's long-context pricing threshold.
Price overrides use their input rate for cached input too.

### How a status is decided

The model gets only the saved reply, its plan and role (or "unspecified"),
and the retrieved passages. Each passage comes with its evidence ID,
release, source location (file § heading, CSV row and line, or PDF page)
and scope. Labels, expected citations and example corrections stay in
`checker/verify_eval.py`, the scorer. For each claim, the model returns the
exact span of the reply, a verdict, and citations. A citation is an
evidence ID, an exact quote and a stance (`supports`, `contradicts`,
`context` or `previous`). Code then checks the following
(`checker/corpus_verify.py`):

* Each span is text from the reply. Together the spans cover every content
  word of the reply and every role or plan it names. Anything left out is
  an omitted claim.
* Each cited ID was retrieved for this case, from the right release.
  Supporting, contradicting and context evidence must come from the current
  release, and `previous` evidence from the previous release. Each quote
  appears in that passage's text, ignoring only whitespace and curly
  quotes. A permission row's condition must be part of the quote. Failures
  are reported as `wrong_release`, `not_retrieved`, `unknown_id`,
  `quote_not_in_source` or `condition_not_quoted`, and those citations are
  dropped.
* A claim that names a role or plan, such as "Guests can…", only counts as
  verified by evidence that is scoped to that role or plan or names it. A
  quote about the download path doesn't verify guest permission.
  A download claim also needs a deciding quote about downloading (or a
  permission row whose action is `download_report`). A valid guest-view
  quote remains a valid citation but cannot settle guest downloads.
* A plan- or role-specific rule can't settle a reply whose plan or role is
  unspecified. The claim becomes `depends_on_audience`.
* Verified evidence that both supports and contradicts a claim makes it
  `conflicting`.

Statuses:

* **Still correct**: every claim is supported by a verified current quote.
* **Update needed**: at least one claim is contradicted by a verified
  current quote, and every other claim is supported. The corrected draft
  must keep each supported claim's words, its condition words ("only",
  "explicitly"…) and the roles and plans the reply names. It must also drop
  the contradicted text.
* **Needs review**: anything else, such as an omitted claim, missing,
  invalid or conflicting evidence, an unclear role or plan, a draft that
  fails the checks above, or a failed model call. No draft is shown.

### Tests

`python -B -m unittest -v` covers this milestone offline in
`tests/test_verify.py`. The model is a fake provider or a stubbed HTTP
transport, plus one local mock server for the real HTTP path. Retrieval
replays the recorded MiniLM vectors. The tests cover:

* the R07 omitted guest claim (a valid download-path quote still gives
  Needs review), and a fake model misusing the valid v1.9 guest-view quote
  as support for downloads (also Needs review);
* an invented quote, a wrong-release citation, unretrieved and unknown IDs;
* conflicting sources (R11) and a plan-specific rule on a reply with no plan (R28);
* R03, which flags the menu path, keeps CSV and withholds a draft that drops CSV;
* R09, which cites the v2.0 Pro guest row with its sharing condition;
* a budget rejection that makes zero provider calls, a mid-run stop,
  reconciliation, a kept reservation when usage is unknown, and a
  reservation on disk before the call; run totals separate from prior
  ledger entries, cached-token pricing, and offline historical scoring;
* no retries or fallback in the adapter, `--estimate` creating no provider,
  and `--live` needing a budget and a key.

## Layout

```
app.py                 local server: page + /api/sample, /api/config, /api/check
compare.py             compares Local check and AI check on the labeled cases
requirements-ai.txt    optional: the anthropic SDK for the AI check
checker/base.py        shared types (Article, Reply, Passage, CheckResult) and the ReplyChecker interface
checker/local.py       rule-based checker
checker/retrieval.py   per-version passage IDs and BM25 retrieval
checker/ai.py          prompt, schema, model clients (Claude, OpenAI, Fake), citation resolution, status rules
checker/evaluate.py    scoring used by compare.py and the tests
checker/__init__.py    CheckerRegistry: which checkers the server offers
data/sample.json       sample article (v1.8, v1.9) and three saved replies
static/                index.html, style.css, app.js
tests/cases.json       labeled cases: inputs, correct answer (labels), exact local results (expected)
tests/fake_model_responses.json   recorded model answers for every labeled reply
tests/test_checker.py  local checker and server (Milestone 1)
tests/test_ai.py       AI checker, retrieval, guards, compare, AI mode in the server

corpus_search.py       Milestone 2B CLI: query one release, benchmark retrieval
requirements-search.txt  optional: pypdf + sentence-transformers for corpus search
checker/corpus.py      manifest loader (Markdown sections, CSV rows, PDF pages)
checker/search.py      release/scope filters, keyword, semantic, hybrid (RRF), embedding cache
checker/corpus_eval.py retrieval benchmark scoring
data/cedarline_reports/  demo corpus kit (manifest, sources, saved replies, evaluation labels)
tests/test_corpus.py   loader, filters, product cases, fusion, cache, benchmark, CLI
tests/fixtures/minilm_recorded.json  recorded real embeddings for offline tests
tests/record_embeddings.py           re-records that fixture

verify_corpus.py       Milestone 3A CLI: --estimate (offline), --live (budgeted), --score
checker/corpus_verify.py  case inputs, retrieval, prompt/schema, citation checks, status rules
checker/pilot.py       prepares requests and the cost bound; sequential budgeted runner
checker/budget.py      prices, upper-bound estimate, persisted spend ledger
checker/verify_eval.py scorer (the only 3A module that reads labels)
tests/test_verify.py   verifier, adapter, ledger and CLI tests (fake provider, no network)
runs/spend-ledger.json spend ledger (Git-ignored)
runs/verify-*.json     live run records (Git-ignored)
runs/retrieval-*.json  saved benchmark results (--out)
.cache/embeddings/     embedding cache (safe to delete)
```

To use a different model provider, write a class with `name` and
`complete(request) -> ModelResponse` (see `AnthropicModel` in `checker/ai.py`)
and return it from `AIConfig.make_model()`. Retrieval, citation checks and
status rules stay the same.
