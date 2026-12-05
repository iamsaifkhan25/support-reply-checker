# Support Reply Checker — Milestone 2B

A local page where a support lead checks whether saved customer replies still
match an updated Help Centre article, plus (Milestone 2B) a version-aware
search over the Cedarline Reports demo corpus. See
[Corpus search](#corpus-search-milestone-2b) below. Two checkers, chosen on the page:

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

## Layout

```
app.py                 local server: page + /api/sample, /api/config, /api/check
compare.py             compares Local check and AI check on the labeled cases
requirements-ai.txt    optional: the anthropic SDK for the AI check
checker/base.py        shared types (Article, Reply, Passage, CheckResult) and the ReplyChecker interface
checker/local.py       rule-based checker
checker/retrieval.py   per-version passage IDs and BM25 retrieval
checker/ai.py          prompt, schema, model clients (Claude, Fake), citation resolution, status rules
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
runs/retrieval-*.json  saved benchmark results (--out)
.cache/embeddings/     embedding cache (safe to delete)
```

To use a different model provider, write a class with `name` and
`complete(request) -> ModelResponse` (see `AnthropicModel` in `checker/ai.py`)
and return it from `AIConfig.make_model()`. Retrieval, citation checks and
status rules stay the same.
