# HANDOFF.md

Written for a future Claude session (or any developer) picking this project up
to integrate it into the larger project with the job scraper and web interface.
State as of commit `cee5c6e` on `main`. Read `CLAUDE.md` for architecture and
`README.md` for the benchmark tables; this file adds what those don't: what is
decided, what is trusted, and what is open.

## What the project is

`job_matcher.py` is a single-file tool that scores (resume, job) pairs and
writes one JSONL record per pair above a cut-off. Five modes, each a different
way of reading a Qwen model:

| Mode | How it scores | Output `probs` key |
|---|---|---|
| `embed` | Qwen3-Embedding-0.6B cosine, SQLite cache | `similarity` |
| `rank` | Qwen3-Reranker-0.6B yes/no | `match` |
| `classify` (default) | 3-way full-phrase logit read | `strong match` / `possible match` / `no match` |
| `category` | yes/no/maybe single-token read | `yes` / `no` / `maybe` (`top` is the verdict) |
| `criteria` | 4 yes/no reads, product of P(yes) | the `classify` keys plus a `criteria` dict per question |

Record shape: `{"resume_file", "job_file", "probs": {...}, "top": "..."}`.
The CLI is documented in the README Usage section. The model is loaded once and
kept resident; `--time-budget` stops a run gracefully.

## Decisions already made (don't relitigate without new evidence)

- **`rank` replaced the old rank mode** and the default `--min-strong` is 0.2.
  Inputs under 220 words (about 500 tokens) print a reliability warning.
- **No `criteria-decisionmodel` mode.** The reranker asked one question per
  criterion failed the "why" tests (junior CV still scored high on seniority,
  removing tools dropped all four criteria together). Mode was removed.
- **Qwen3-0.6B and Qwen3.5-0.8B are rejected** for classify/criteria. Qwen3.5
  is a hybrid (Gated DeltaNet) model: only usable via llama.cpp, and it can't
  reuse the prompt prefix (`can_rewind` is False, so it rereads everything).
- **Prompt-prefix reuse is in** (`de870ea`): the text shared by all prompts of a
  pair is read once. Scores shift slightly in bf16/Q4 (up to about 0.05 to 0.06);
  in float32 old and new agree to 0.000004. Saved benchmark files predate it for
  the 1.7B runs, so don't compare decimals closely.
- Single-file, dependency-light style is intentional (see CLAUDE.md Code style).
  Don't add packaging.

## Current benchmark state

Ground truth: 7 CV variants of one candidate x 4 scraped jobs (2 QA roles, 1
Java, 1 Delphi). Ranking proof on `cv_1000.md` and `cv_tim_jansen_compact.md`:
QA roles above Java and Delphi, Delphi last. `python benchmark.py check <mode>`
reruns the check on an existing `results_<mode>.jsonl`.

| Run | Proof | Notes |
|---|---|---|
| embed | pass | scores never fall below about 0.35, so no cut-off; ordering only |
| rank | pass | RVO job scores 0.27 to 0.48 on long CVs; Java/Delphi about 0 |
| classify 1.7B | fail on cv_1000 | Delphi 0.15 above Java 0.00 |
| category 1.7B | fail | says yes to most Java; agreement 19/28 |
| criteria 1.7B | pass | hides the RVO role (near 0 on 4 criteria) |
| classify 4B Q4_K_M | pass | Java 0.57 / 0.46 on the long CVs; 14/14 QA >= 0.2 |
| category 4B Q4_K_M | pass | agreement 28/28 (QA yes, Java maybe, Delphi no) |
| criteria 4B Q4_K_M | pass | 14/14 QA saturate at 1.00; Java 0.00 to 0.32 |

The combined per-CV table is in the README ("Combined results"); rebuild it with
`python bench/combined_table.py` (`results_*_4b_q4.jsonl` are the 4B Q4 runs; the
others are 1.7B, `embed`, `rank`). `results.jsonl` and `results_v2.jsonl` are old and
unused.

Caveats on all of it: one candidate, four jobs (two are short public summaries).
The numbers are a sanity check, not measured accuracy. The README's laptop 4B
sweep table (RTX 3060) predates the prompt fixes (empty think block for
Qwen3-1.7B, llama.cpp special tokens) and is labelled as such.

## Recommended pipeline for integration

Staged, cheapest first:

1. `embed` over the whole job pool, keep the top 50 to 100 (no score cut-off).
2. `rank` on the shortlist with `--min-strong 0`, using the full CV (500+ tokens).
3. 4B `category` or `criteria` on the final picks. `category` is the cheapest
   accurate 4B mode here; `criteria` also says which requirement failed.

Avoid `category` and `classify`/`criteria` on 1.7B for decisions. Always pass
`--mode` explicitly. The tool is a CLI that reads files and writes JSONL, so the
simplest integration is to write jobs and resumes to files, call it as a
subprocess, and read the JSONL. Importing `job_matcher` and keeping one model
resident across a long-lived web process is the better option if latency matters;
`Matcher`, `LlamaMatcher`, `Embedder`, `Reranker` are the classes, and
`score(resume, job)` / `score_criteria` / `score_category` take the text of one
pair.

## Speed (what to expect)

- Phone (aarch64, no GPU, 11 GB RAM, 10 cores), 4B Q4_K_M via llama.cpp, with
  prompt reuse: about 20 to 70 s per pair, a 28-pair `classify` or `category`
  sweep about 15 to 25 minutes. Android can kill or reboot long jobs, so a long
  sweep should write results per pair and resume (the bench harnesses did).
- Laptop GPU (RTX 3060 6 GB, GGUF `--gpu-layers -1`, before prompt reuse):
  `classify` about 4 s/pair, `criteria` about 8.5 s/pair.
- bitsandbytes 4-bit on a 13 GB RAM machine thrashes into swap while loading;
  use the GGUF backend there.

## Environment notes

- Python 3.14, torch 2.14, transformers 5.17, llama-cpp-python 0.3.35. No pytest
  installed globally on the phone. The only tests are `tests/test_geo.py`
  (`python -m pytest tests`, geo and length-check tests).
- Models are downloaded from Hugging Face on first use into the HF cache.
  The 4B GGUF is `unsloth/Qwen3-4B-Instruct-2507-GGUF` (Q4_K_M or Q8_0).
- Qwen3.5 under transformers on CPU falls back to slow reference kernels
  (about 2 minutes for 78 tokens); use the GGUF.
- `embeddings.sqlite` (embed cache) and `__pycache__` are local and ignored.

## Integration risks (checked in the code, not load-tested)

- **Long inputs** (handled, see the scraper requirement below). Every benchmark document is
  under about 600 words. `LlamaMatcher` has a fixed `n_ctx=8192`, and a prompt
  over that failed mid-run with `RuntimeError: llama_decode returned 1` after the
  model had loaded (tested with `n_ctx=512`). `main()` now checks lengths with
  the tokenizer before any model loads: an over-long resume is an error, an
  over-long job is shortened (`_shorten_job`: clean links/images/repeats, then
  keep the title and the paragraphs the embedder rates most job-like, in order)
  with a stderr warning and `"truncated": true` on its records.
  **Quality is only partly good**: on a synthetic noisy page (the real job in the
  middle, three other vacancies as related listings, junk text) it kept 2 of 6
  real paragraphs and 5 related-listing paragraphs, against 0 of 6 for a plain
  cut. Related listings read as job text to the embedder, so they crowd out the
  real one. Scoring is also slow on a phone CPU (about 240 s for 58 paragraphs
  while the CPU was shared). Tested end to end in `rank` mode with a
  21,500-token job (cut to 6,308 tokens) and with a 19,000-token resume (error
  after about 40 s of imports, no model load). Not run through the 4B GGUF.
- **Not thread-safe.** `LlamaMatcher` rewinds `llm.n_tokens` and the HF path
  deep-copies a KV cache per call; one model instance must serve one request at
  a time. A web interface needs a queue or a single worker process.
- **Slow, so asynchronous.** 20 to 70 s per pair on the phone, about 4 to 9 s on
  the laptop GPU. Run scoring as a background job and store results; don't score
  inside a request.
- **Memory.** Keep to one logit-read model plus the embedder and reranker
  (each about 1.2 GB) loaded at once on an 11 GB machine; the 4B Q4 GGUF is about
  2.5 GB.
- **Embed cache keys** are (path, start, end, mtime_ns, model). With a remote
  database the path is a `db://jobs/...` reference and the mtime is stored with
  the listing, so the same keys work on every machine (see README, Remote
  database).
- **Prompt injection.** Scraped job text and uploaded CVs go straight into the
  prompt. A hostile job ad could try to steer its own score; treat scores as
  advisory and don't give the model any tools.
- **No pinned dependencies.** There is no `requirements.txt`; the versions that
  worked are listed under Environment notes.
- **Upstream tracking is unset on this checkout**: use `git push origin main`.

## Measured on the real scraped jobs

`~/job-suite/job-scraper/jobs/` holds 876 jobs (checked with the Qwen3 tokenizer).
Median 1,012 tokens, 95th percentile 2,113, longest 5,519. 4 jobs are over
3,000 tokens and **none is over the 6,300-token budget**, so the shortening above
does not trigger on this data. The longest jobs (tender_link, circle8,
working_nomads) are genuinely long single listings (tender documents, a company
page), not navigation or related listings. The scraper requirement below is a
precaution for new sources, not a fix for a current problem.

## Scraper requirement (precaution; no current source needs it)

Jobs over the token budget are almost certainly carrying scraped page furniture
(navigation, cookie banners, related listings), not job text. `job_matcher` only
reports this (warning and `"truncated": true`); the fix belongs in the scraper:

- Scrape only the one listing, in this order of preference: (1) the page's
  schema.org `JobPosting` JSON-LD block when present, which holds that listing's
  title and description; (2) otherwise only the main content element that
  contains the job title (`<main>` or `<article>`); (3) drop link-heavy blocks,
  and blocks that link to other vacancies on the same site ("related listings").
  Related listings change between scrapes, so comparing scrapes (below) will not
  remove them.
- Scrape the same site more than once, find the blocks that are identical on all
  scrapes (menus, footers, banners), and remove them before the markdown
  conversion.
- Flag the scraper (source) that produced a truncated job, so it can be improved.
- Shorten there, not here: `job_matcher` can only guess which paragraphs are the job.

## Open items and suggestions

- **Hand-label 30 to 50 scraped jobs** (about 1,500 jobs exist in the scraper
  project) to calibrate the stage cut-offs and replace the four-job benchmark.
  This is the most valuable next step.
- Rerun the README's older laptop 4B sweeps with the current prompts and prompt
  reuse; add embed/rank/criteria to the same comparison on the target machine.
- Per-criterion reranker wording was not pursued further.
- `geo.py` / `geo_data.py` (travel-time estimates) are not imported by
  `job_matcher.py`; decide whether the integrated project should use them as a
  filter or a display field.

## Working conventions with this user

- Commit and push straight to `main`; no feature branches.
- Update README/CLAUDE.md/AGENTS.md together when modes, flags or architecture
  change (`CLAUDE.md` and `AGENTS.md` must stay in sync).
- Benchmark and harness scripts are in `bench/` (see `bench/README.md`); their
  paths are hard-coded to the phone. The phone's clock is UTC; the user is UTC+1.
- The user wants regular progress updates (every 10 minutes) during long runs.
