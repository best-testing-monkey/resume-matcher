# job_matcher

Match a pool of resumes against scraped job descriptions using a small local LLM.
Built on Qwen3 (4-bit quantized on GPU; on CPU either bfloat16 via
HuggingFace transformers or any GGUF quant via llama.cpp) with a
SemIf-style logit read — no text generation. Prompts use the model's chat
template with a strict-recruiter system prompt. Five scoring modes
(`--mode`): `classify` (default) compares the mean log-probability of the
full phrases "strong match" / "possible match" / "no match"; `criteria`
scores role, skills, seniority and practical requirements as separate yes/no
reads; `category` is a constrained yes/no/maybe verdict with a confidence
factor; `embed` skips the generative model entirely
and takes the cosine similarity between bi-encoder embedding vectors of the
two documents; `rank` asks the small Qwen3-Reranker-0.6B one yes/no
question per pair. `benchmark.py` verifies ranking and verdict
agreement against labeled ground truth.

## Why this exists

Feeding a full LLM to score "does this resume fit this job?" is slow and expensive.
This module loads the model once, keeps it resident in memory, and scores
hundreds of pairs in one run. Output is a lean JSONL of confident matches only.

## Requirements

- Python 3.10+
- NVIDIA GPU with ~5 GB free VRAM (6 GB card, realistic budget) — this is
  the bnb 4-bit path's *GPU* footprint. Loading it also needs ~8-10 GB of
  *system RAM* to stage the full bf16 checkpoint before quantizing, which can
  thrash into swap and never finish on a RAM-constrained machine (e.g. 13 GB
  total, shared with other processes) even though the GPU itself has plenty
  of free VRAM. If that happens, use the llama.cpp/GGUF backend with
  `--gpu-layers -1` instead (see the GGUF section below) — it offloads an
  already-quantized file straight to GPU with no RAM staging step.
- CPU-only machines also work. Three paths, fastest last:
  - HuggingFace bf16 (default): weights are memory-mapped; even the 4B model
    runs, just slowly (~3-11 min/pair). int8 weight-only via torchao is
    available with `--int8` but brings no speed gain on ARM (int4 is not
    usable on aarch64 — it requires the `mslk` package, which has no ARM
    wheel).
  - llama.cpp: pass a GGUF file with `--model path/to/model.gguf` (requires
    `llama-cpp-python`). Roughly 2x faster than HF bf16 at a fraction of the
    memory, with quant levels from Q2_K up to Q8_0 to trade speed for
    precision. Add `--gpu-layers -1` (needs a CUDA-enabled build) to offload
    the whole model to GPU instead. See the GGUF section below.
- Dependencies:

```bash
pip install torch transformers bitsandbytes accelerate
# bitsandbytes is only needed on GPU; on CPU: pip install torch transformers accelerate
# optional: torchao (for --int8), llama-cpp-python (for the GGUF backend)
# --mode rank and --mode embed download their own ~1.2 GB models on first use
```

## Usage

```bash
python job_matcher.py --resume cv.md --jobs "jobs/*.md"                  # classify (default)
python job_matcher.py --resume cv.md --jobs "jobs/*.md" --mode embed     # coarse pre-filter
python job_matcher.py --resumes "pool/*.md" --jobs "jobs/**/*.md" --mode rank --out results.jsonl
```

| Flag | Meaning |
|---|---|
| `--resume`, `--resumes` | one resume file, or glob pattern(s) |
| `--jobs`, `--jobs-file` | glob pattern(s), or a file with one pattern per line |
| `--progress` | embed mode: print `embedded i/n` to stderr after each listing |
| `--mode` | `classify`, `criteria` (alias `--criteria`), `category`, `embed`, `rank` |
| `--min-strong` | cut-off for writing a record (default 0.2) |
| `--out` | JSONL output file (default stdout) |
| `--model` | override the model; a `.gguf` path selects llama.cpp |
| `--embed-model`, `--embed-cache` | embed mode model and SQLite cache (no `--embed-cache` with a remote database) |
| `--database-url` | use a [remote database](#remote-database-optional) (default `$JOBHUNTER_DATABASE_URL`) |
| `--rank-model` | rank mode model |
| `--int8`, `--gpu-layers` | CPU int8 weights (HF); GPU offload (GGUF) |
| `--time-budget` | stop after this many seconds, keeping written records (not in embed mode) |

Resumes under 220 words (about 500 tokens) print a reliability warning.

Length check (all modes except `embed`): before any model loads, the tokenizer
counts every resume and job. A resume that leaves under 500 tokens of the
7,500-token limit for resume + job (the llama.cpp context is 8,192) stops the run
with an error. A job that does not fit is shortened in two steps: link targets, images and
repeated paragraphs are removed first; if it is still too long, the embedding
model (loaded only then, in float32 on CPU) scores each paragraph on how much it
reads like the job itself, and the title paragraph plus the best-scoring ones are
kept in their original order. A warning names the file (a job that long usually
contains scraped navigation or boilerplate) and its records carry
`"truncated": true`. Scoring costs a few seconds per paragraph on a phone CPU.
On a noisy test page with other vacancies mixed in, this kept 2 of the 6 real job
paragraphs where a plain cut kept 0; related listings look like jobs too, so the
scraper still needs to remove them.

## Other files

- `benchmark.py run <mode>` scores `resumes/*.md` against `jobs/*.md` into
  `results_<mode>.jsonl` and checks the ranking proof; `check <mode>` re-checks.
- `build_report.py results.jsonl --out-dir reports` turns embed-mode output into
  a markdown and HTML report.
- `bench/` holds the benchmark harnesses (see `bench/README.md`);
  `python bench/combined_table.py` prints the combined table below.
- `remote_store.py` holds the remote-database embedding cache and the one-time
  import of local caches.
- `geo.py` and `geo_data.py` estimate car and public-transport travel time to a
  job location (estimates, not routing). Test with
  `python -m pytest tests/test_geo.py` (needs `pytest`).

## Example results

> The llama.cpp (GGUF) numbers in the laptop sweep below were measured before a
> prompt fix (the chat markers are now read as special tokens). Re-run the
> benchmark before relying on them. The Qwen3-1.7B numbers are current.

Real run: one CV (senior test automation engineer) in 6 length variants plus a
compact version, scored against 4 scraped freelance job listings. Cells show
P(strong match) / P(no match); Qwen3-1.7B on CPU, chat-templated prompt with
full-phrase scoring, `--min-strong 0.0`:

| Resume | TAE (overheid) | Java dev (medior) | Tester (RVO) | Delphi specialist |
|---|---|---|---|---|
| cv_tim_jansen_compact.md | 1.00/0.00 | 0.06/0.94 | 0.53/0.47 | 0.00/1.00 |
| cv_1000.md | 1.00/0.00 | 0.00/1.00 | 1.00/0.00 | 0.15/0.85 |
| cv_750.md | 1.00/0.00 | 0.98/0.02 | 1.00/0.00 | 0.40/0.59 |
| cv_500.md | 1.00/0.00 | 0.55/0.43 | 0.95/0.05 | 0.00/1.00 |
| cv_250.md | 1.00/0.00 | 0.18/0.80 | 1.00/0.00 | 0.00/1.00 |
| cv_150.md | 1.00/0.00 | 0.00/0.99 | 0.96/0.04 | 0.00/1.00 |
| cv_100.md | 0.99/0.00 | 0.16/0.80 | 0.94/0.03 | 0.01/0.99 |

All 14 QA pairs reach the 0.2 cut-off, as do 3 of the 14 Java and Delphi pairs.
The ranking proof passes for the compact CV and **fails for cv_1000**, where
Delphi (0.15) ranks above Java (0.00). Many scores sit at 0.00 or 1.00, so they
cannot rank good matches against each other.

Runtime with the CLI on a 6-core aarch64 CPU (11 GB RAM, no GPU) was measured at
74 min for 28 pairs (~2.6 min/pair), before prompt reuse (below) was added.

### Prompt reuse

The text that a pair's prompts share (system prompt, job and resume) is read
once; each option or criterion only adds its own few tokens. One short pair
(cv_250 x Java), old versus new, on the phone:

| Model | classify | category | criteria |
|---|---|---|---|
| Qwen3-1.7B (HF) | 49s → 25s | 55s → 21s | 146s → 39s |
| Qwen3-4B Q4_K_M (llama.cpp) | 53s → 21s | 54s → 18s | 147s → 23s |

Scores can move slightly, because low-precision models round differently when
the text arrives in two parts: up to 0.05 on 1.7B (bfloat16) and 0.06 on a
mid-range 4B Q4 criterion. In float32 (Qwen3-0.6B) old and new agree to within
0.00001. The timings and saved results elsewhere in this file were produced
without reuse unless stated. Recurrent and hybrid GGUF models (for example
Qwen3.5) cannot be rewound, so llama.cpp rereads the whole prompt for them.

### Criteria mode (`--mode criteria`)

Rerun after the prompt fix (all 28 pairs, `results_criteria.jsonl`): the 1.7B
model no longer answers "yes" to everything and passes the ranking proof, but
it is still unreliable. Only 8 of the 14 QA pairs reach the 0.2 cut-off, and
the compact CV gets 0.000 on all four criteria for the RVO tester role. On the
4B Q4_K_M GGUF (`results_criteria_4b_q4.jsonl`) 14 of 14 QA pairs and 1 of 14
Java/Delphi pairs reach it, though most QA scores saturate at 1.000.

Before the prompt fix, P(yes) was 1.000 for every criterion on the 4 pairs
tried, even the 100-token CV against the Delphi role.

### Category mode (`--mode category`)

Uses single-token labels yes/no/maybe — multi-token labels are unusable here:
"mismatch" tokenizes with a highly predictable tail, which inflates its mean
log-probability so much that *every* pair scored P(mismatch) = 1.0 regardless
of prompt (6 prompt variants tried). With yes/no/maybe the same saturation
flips direction: before the prompt fix, the full sweep (28 pairs, ~2h10m) said
"yes" to every pair. After it (`results_category.jsonl`) verdict agreement with
ground truth is 19/28: all 14 QA pairs are "yes", but so are 6 of the 7 Java
pairs; Delphi gets 4 "no", 1 "maybe" and 2 "yes". The ranking proof fails. Not
usable with the CPU fallback model.

### llama.cpp (GGUF) backend

Pass any GGUF file with `--model` to switch from HuggingFace transformers to
llama.cpp — the fast CPU path. The HF tokenizer is used only for chat-template
formatting; all inference runs through llama.cpp (`n_ctx=8192`, all cores).

```bash
pip install llama-cpp-python   # builds from source on aarch64; on weak
                               # machines build gently: nice -n 19 env \
                               # CMAKE_BUILD_PARALLEL_LEVEL=2 pip install llama-cpp-python
HF_HUB_DISABLE_XET=1 huggingface-cli download unsloth/Qwen3-4B-Instruct-2507-GGUF \
    Qwen3-4B-Instruct-2507-Q4_K_M.gguf
python job_matcher.py --resume cv.md --jobs "jobs/*.md" \
    --model ~/.cache/huggingface/hub/models--unsloth--Qwen3-4B-Instruct-2507-GGUF/snapshots/*/Qwen3-4B-Instruct-2507-Q4_K_M.gguf
```

(`HF_HUB_DISABLE_XET=1` works around xet CDN errors on flaky networks.) The
unsloth repo offers quants from Q2_K up to Q8_0 — lower quants are faster and
smaller, Q8_0 is near-lossless. Measured on the 6-core aarch64 CPU, Qwen3-4B,
classify mode:

| Backend / quant | cv_1000 x Delphi | cv_100 x RVO tester | Resident RAM |
|---|---|---|---|
| HF bf16 | 10m49s, no match 1.0 | 3m00s, strong 1.0 | ~8 GB (mmap) |
| GGUF Q4_K_M | 5m35s, no match 1.0 | 2m40s, strong 1.0 | ~2.4 GB |
| GGUF Q8_0 | 4m36s, no match 1.0 | — | ~4.3 GB |

Verdicts are identical across backends on these probe pairs — the 4B
discriminates decisively even at Q4_K_M, at ~2x the speed and under a third
of the memory of HF bf16. Note that Q8_0 is *faster* than Q4_K_M here:
K-quant decompression costs more CPU per weight than Q8_0's simpler layout,
so on this device the quant ladder trades memory, not speed.

#### GPU offload (`--gpu-layers`)

The GGUF/llama.cpp backend can also target the GPU directly, sidestepping
bitsandbytes' RAM-heavy staging step entirely: llama.cpp memory-maps the
already-quantized file and offloads layers straight to VRAM. Requires
`llama-cpp-python` built with CUDA support:

```bash
CMAKE_ARGS="-DGGML_CUDA=on" FORCE_CMAKE=1 pip install --force-reinstall --no-cache-dir llama-cpp-python
# on weak/shared machines, throttle the build like the CPU case:
# nice -n 19 env CMAKE_BUILD_PARALLEL_LEVEL=2 CMAKE_ARGS="-DGGML_CUDA=on" FORCE_CMAKE=1 pip install ...

python job_matcher.py --resumes "resumes/*.md" --jobs "jobs/*.md" --mode classify \
    --model path/to/Qwen3-4B-Instruct-2507-Q4_K_M.gguf --gpu-layers -1
```

`--gpu-layers -1` offloads every layer; a positive number offloads that many
layers and leaves the rest on CPU, for GPUs too small to hold the whole
model.

#### Full mode sweep: Qwen3-4B, CPU vs GPU offload (16-core x86_64, RTX 3060 Laptop 6 GB, 13 GB system RAM)

Full 28-pair sweep (7 resumes x 4 jobs) per mode, GGUF Q4_K_M,
`--min-strong 0.0`. Both backends pass the ranking proof (QA roles top,
Delphi last) for every mode below — the 4B model discriminates decisively
regardless of CPU or GPU:

| Mode | CPU (llama.cpp, all cores) | GPU (`--gpu-layers -1`) | Speedup |
|---|---|---|---|
| embed | 23m15s cold / 5.7s warm-cache (11 docs) | 11.9s | — |
| classify | 52m48s (~113s/pair) | **1m56s** (~4.2s/pair) | ~27x |
| category | 52m48s, 28/28 verdict agreement | **1m33s**, 28/28 verdict agreement | ~34x |
| criteria | reduced 8-pair sample only (overlapped with an unrelated build on this run, so the number is unreliable) | **3m59s** (full 28 pairs, ~8.5s/pair) | — |

Category mode's 28/28 ground-truth agreement is a large improvement over the
1.7B CPU fallback's 19/28 (above) — the 4B model,
not the option-encoding, was the limiting factor there.

The bitsandbytes 4-bit GPU path (this repo's default `--model` behavior on
CUDA machines) could not be benchmarked on this hardware: loading it stages
the entire bf16 checkpoint (~8 GB) in system RAM before quantizing to GPU,
which thrashed into swap and never completed on this 13 GB RAM machine, even
though the GPU itself has ample free VRAM. GGUF with `--gpu-layers` never
needs that staging step, making it the more RAM-robust way to use a GPU on a
memory-constrained machine.

### Embed mode (`--mode embed`)

No generative model at all: each document is embedded once with a bi-encoder
(default `Qwen/Qwen3-Embedding-0.6B`, override with `--embed-model`), and a
pair's score is the cosine similarity between the two vectors. Documents
longer than 8000 characters are embedded in paragraph-packed sections; every
section vector is cached in SQLite (`--embed-cache`, default
`embeddings.sqlite`), keyed by file name, section start+end character
offsets, last-modified time and model. Re-runs only embed what changed, so
this mode is nearly free after the first pass and scales to large resume
pools: embed everything once, then matching is a dot product.

Benchmark (Qwen3-Embedding-0.6B, cosine similarity, 6-core aarch64 CPU):

| Resume | TAE (overheid) | Java dev (medior) | Tester (RVO) | Delphi specialist |
|---|---|---|---|---|
| cv_tim_jansen_compact.md | 0.735 | 0.488 | 0.649 | 0.355 |
| cv_1000.md | 0.732 | 0.488 | 0.650 | 0.365 |
| cv_750.md | 0.738 | 0.532 | 0.681 | 0.390 |
| cv_500.md | 0.734 | 0.506 | 0.672 | 0.385 |
| cv_250.md | 0.690 | 0.478 | 0.651 | 0.349 |
| cv_150.md | 0.712 | 0.460 | 0.646 | 0.355 |
| cv_100.md | 0.703 | 0.505 | 0.663 | 0.386 |

Every CV variant ranks TAE > RVO > Java > Delphi, so the ranking proof
**passes for both long CVs**, with even steps between the jobs (QA roles
~0.65-0.74, Java ~0.49, Delphi ~0.35-0.39). Scores are stable across CV lengths —
even the 100-token CV ranks correctly, though that is topical agreement
more than requirement checking.

Runtime: a few seconds of compute for the 11 documents on first pass
(plus a one-time ~1.2 GB model download); a warm-cache rerun of all 28
pairs takes ~70 s on this device, almost all of it model load, and
reproduces the scores bit-for-bit.

Use it as a coarse pre-filter: shortlist with embeddings, then run the 4B
logit read on the shortlist for an actual verdict. Cosine similarity is a
ranking signal, not a calibrated probability — in a homogeneous job pool all
scores land in a narrow band.

### Rank mode (`--mode rank`)

Asks Qwen3-Reranker-0.6B (override with `--rank-model`) one yes/no question
per pair under a strict-recruiter instruction; the score is P("yes"). It is
meant as the requirements check on an embed-mode shortlist on machines where
the 4B model is too slow:

```bash
python job_matcher.py --resume cv.md --jobs "shortlist/*.md" --mode rank --min-strong 0
```

Full 28-pair sweep on the same phone (aarch64 CPU, no GPU), about 6 minutes
including model load (~15-19 s per pair with the long CVs, ~10 s with
cv_100):

| Resume | TAE (overheid) | Java dev (medior) | Tester (RVO) | Delphi specialist |
|---|---|---|---|---|
| cv_tim_jansen_compact.md | 0.990 | 0.012 | 0.325 | 0.000 |
| cv_1000.md | 0.980 | 0.017 | 0.335 | 0.000 |
| cv_750.md | 0.992 | 0.024 | 0.476 | 0.000 |
| cv_500.md | 0.994 | 0.004 | 0.268 | 0.000 |
| cv_250.md | 0.994 | 0.008 | 0.936 | 0.000 |
| cv_150.md | 0.999 | 0.005 | 0.974 | 0.000 |
| cv_100.md | 0.999 | 0.178 | 0.986 | 0.000 |

The ranking proof **passes** for both long CVs. Removing Cypress, Playwright
and TypeScript from the compact CV drops the test-automation job from 0.99 to
0.37 and the RVO tester job from 0.32 to 0.02.

Caveats:

- **Short CVs score too high** (the CLI warns under 220 words, about 500
  tokens) on the RVO tester job (0.94-0.99 against
  0.27-0.48 for the longer ones). Use a CV of 500 tokens or more.
- **The instruction wording matters.** With a plain relevance instruction
  ("retrieve resumes of candidates relevant to it") the compact CV scored 0.95
  on the tester job and 0.38 on the Java job.
- **Scores are not calibrated.** Rank with them; the default `--min-strong 0.2`
  is not a tested cut-off. Only four jobs have been tried.

### Small models tried and not adopted

Tried on the phone for matching with models under 1.7B. The code for these is
not in the repo, and only the sample CVs and four jobs were used.

- **Qwen3-0.6B, classify.** On the compact CV it barely separated the jobs: TAE
  0.70, Java 0.66, RVO 0.55, Delphi 0.54.
- **Qwen3-Reranker-0.6B, one question per criterion** (the four `criteria`
  texts, combined the same way). It passed the ranking proof; 13 of 14 QA pairs
  and 1 of 14 Java/Delphi pairs reached 0.2, at about 60 s per pair. The four
  answers mostly moved together, so it did not say why a job failed: a junior
  version of the compact CV still got 0.97 and 0.76 on seniority, and a non-Dutch
  version 0.97 and 0.48 on practical requirements (TAE and RVO jobs).
- **Qwen3.5-0.8B (Q8_0 GGUF), classify.** Failed the ranking proof: Delphi
  ranked above Java for all 7 CVs, and every score was between 0.27 and 0.62.
- **Qwen3.5-0.8B, criteria.** None of the 28 pairs reached 0.2, and changes to
  the CV moved all four criteria together.

Under `transformers`, Qwen3.5 fell back to a reference implementation that took
about 2 minutes for a 78-token prompt on this CPU; llama.cpp took about 14 s per
pass on the longest CV.

### Benchmark verdict

`python benchmark.py check <mode>` verifies the ranking proof (QA roles top,
Delphi last, for cv_1000 and cv_tim_jansen_compact). Latest results from the
phone; each cell is compact CV / cv_1000:

| Mode | TAE | Tester (RVO) | Java | Delphi | Proof |
|---|---|---|---|---|---|
| embed | 0.74 / 0.73 | 0.65 / 0.65 | 0.49 / 0.49 | 0.36 / 0.37 | pass |
| rank | 0.99 / 0.98 | 0.33 / 0.34 | 0.01 / 0.02 | 0.00 / 0.00 | pass |
| classify, 1.7B | 1.00 / 1.00 | 0.53 / 1.00 | 0.06 / 0.00 | 0.00 / 0.15 | fails on cv_1000 |
| category, 1.7B | yes / yes | yes / yes | yes / yes | no / yes | fail |
| criteria, 1.7B | 0.09 / 1.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | pass, but hides RVO |
| classify, 4B Q4_K_M | 1.00 / 1.00 | 1.00 / 1.00 | 0.46 / 0.57 | 0.00 / 0.00 | pass |
| category, 4B Q4_K_M | yes / yes | yes / yes | maybe / maybe | no / no | pass |
| criteria, 4B Q4_K_M | 1.00 / 1.00 | 1.00 / 1.00 | 0.03 / 0.01 | 0.00 / 0.00 | pass |

The 1.7B probabilities are weakly calibrated: usable as an indicator, not a
decision.

The 4B Q4_K_M rows were run on the phone with the current prompts and prompt
reuse (`results_classify_4b_q4.jsonl`, `results_category_4b_q4.jsonl`,
`results_criteria_4b_q4.jsonl`). The full 56-pair `classify` and `category`
sweeps took about 35 minutes together (20 to 70 s per pair). `classify`: all 14
QA pairs reach 0.2 and 2 of the 14 Java and Delphi pairs do (Java on the two long
CVs, 0.57 and 0.46). `category`: verdict agreement 28/28 (14 QA "yes", 7 Java
"maybe", 7 Delphi "no"), against 19/28 on 1.7B. Only one candidate and four jobs,
so treat this as a sanity check, not a measured accuracy.

In the laptop sweep on Qwen3-4B (GGUF, before the llama.cpp fix) and the phone
sweep above, **classify, criteria, category and embed mode all pass** the ranking proof — see the full sweep table in the GGUF
section above. The 1.7B CPU fallback's weak results in criteria/category
were a model-capacity limitation, not a flaw in those scoring methods.

### Combined results

All 28 pairs, every mode (`python bench/combined_table.py`). `cl` is P(strong
match) from classify, `ca` the category verdict, `cr` P(all four criteria yes)
from criteria; `1.7` is Qwen3-1.7B (HF bf16), `4B` is Qwen3-4B Q4_K_M
(llama.cpp); all run on the phone.

```
cv_100
job      embed   rank  cl1.7  ca1.7  cr1.7   cl4B   ca4B   cr4B
TAE       0.70   1.00   0.99    yes   1.00   1.00    yes   1.00
RVO       0.66   0.99   0.94    yes   0.03   1.00    yes   1.00
Java      0.51   0.18   0.16    yes   0.00   0.07  maybe   0.32
Delphi    0.39   0.00   0.01     no   0.00   0.00     no   0.00

cv_1000
job      embed   rank  cl1.7  ca1.7  cr1.7   cl4B   ca4B   cr4B
TAE       0.73   0.98   1.00    yes   1.00   1.00    yes   1.00
RVO       0.65   0.33   1.00    yes   0.00   1.00    yes   1.00
Java      0.49   0.02   0.00    yes   0.00   0.57  maybe   0.01
Delphi    0.36   0.00   0.15    yes   0.00   0.00     no   0.00

cv_150
job      embed   rank  cl1.7  ca1.7  cr1.7   cl4B   ca4B   cr4B
TAE       0.71   1.00   1.00    yes   1.00   1.00    yes   1.00
RVO       0.65   0.97   0.96    yes   0.10   1.00    yes   1.00
Java      0.46   0.00   0.00     no   0.00   0.00  maybe   0.00
Delphi    0.36   0.00   0.00     no   0.00   0.00     no   0.00

cv_250
job      embed   rank  cl1.7  ca1.7  cr1.7   cl4B   ca4B   cr4B
TAE       0.69   0.99   1.00    yes   1.00   1.00    yes   1.00
RVO       0.65   0.94   1.00    yes   0.73   1.00    yes   1.00
Java      0.48   0.01   0.18    yes   0.00   0.00  maybe   0.00
Delphi    0.35   0.00   0.00     no   0.00   0.00     no   0.00

cv_500
job      embed   rank  cl1.7  ca1.7  cr1.7   cl4B   ca4B   cr4B
TAE       0.73   0.99   1.00    yes   1.00   1.00    yes   1.00
RVO       0.67   0.27   0.95    yes   0.53   1.00    yes   1.00
Java      0.51   0.00   0.55    yes   0.00   0.01  maybe   0.00
Delphi    0.39   0.00   0.00  maybe   0.00   0.00     no   0.00

cv_750
job      embed   rank  cl1.7  ca1.7  cr1.7   cl4B   ca4B   cr4B
TAE       0.74   0.99   1.00    yes   1.00   1.00    yes   1.00
RVO       0.68   0.48   1.00    yes   0.03   1.00    yes   1.00
Java      0.53   0.02   0.98    yes   0.16   0.02  maybe   0.00
Delphi    0.39   0.00   0.40    yes   0.00   0.00     no   0.00

cv_tim_jansen_compact
job      embed   rank  cl1.7  ca1.7  cr1.7   cl4B   ca4B   cr4B
TAE       0.73   0.99   1.00    yes   0.09   1.00    yes   1.00
RVO       0.65   0.32   0.53    yes   0.00   1.00    yes   1.00
Java      0.49   0.01   0.06    yes   0.00   0.46  maybe   0.03
Delphi    0.36   0.00   0.00     no   0.00   0.00     no   0.00
```

## Remote database (optional)

`job_matcher.py` can read listings and resumes from the database shared with
`job-scraper` and `job-hunter`, and cache embeddings there. Install the
`jobstore` package from the scraper repository:

```bash
pip install -e "<job-scraper checkout>/jobstore[postgres]"
export JOBHUNTER_DATABASE_URL=postgresql://user:password@host/dbname   # or libsql://...
# libSQL / Turso also needs: export JOBHUNTER_DATABASE_TOKEN=...
python job_matcher.py --resume resumes/cv.md --mode embed          # jobs default to db://jobs/*.md
python job_matcher.py --resume db://resumes/1.md --jobs "db://jobs/hero-*.md" --mode embed
```

`--embed-cache` is not used with a database. On first use, local
`embeddings*.sqlite` vectors for already-imported listings are uploaded.
Without a database URL or `db://` paths, `jobstore` is not needed.
