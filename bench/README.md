# bench/

Scripts used for the benchmarks recorded in the top-level README. They are
one-off harnesses, not a framework: paths are hard-coded to the phone they ran on
(`/home/ubuntu/resume-matcher`, `~/resume-matcher-bench/<dir>`), so adjust the
paths before running elsewhere. Run them with `python3`; results go to the
`results_*.jsonl` files in the repo root, or to a work directory next to the
script.

| Directory | What it did |
|---|---|
| `queue/run.sh` | Restartable queue: `benchmark.py` for classify, rank, category, criteria, then GGUF 4B classify and category via the CLI |
| `crit/` | Criteria harness: CV variants (`variants.py`), the per-criterion reranker experiment, the 1.7B and 4B variant runs, `report.py` |
| `q35/` | Qwen3.5-0.8B GGUF classify and criteria test (rejected, see README) |
| `rerun/run.py` | 1.7B classify and category rerun with the prompt read once per pair |
| `reuse/` | Old-vs-new checks for prompt reuse (`check.py`, `check32.py` float32). They import `old_matcher.py`, the pre-reuse module: `git show 2cbf2d4:job_matcher.py > old_matcher.py` |
| `q4b/` | 4B Q4_K_M classify and category sweep (resumable, `run.sh` restarts on failure) |
| `combined_table.py` | Prints the combined per-CV table of all `results_*.jsonl` files |
