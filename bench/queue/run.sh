#!/bin/bash
# Sequential benchmark queue. Safe to restart: finished runs are skipped.
cd /home/ubuntu/resume-matcher || exit 1
B=$HOME/resume-matcher-bench
export HF_HUB_OFFLINE=1
exec 9>$B/lock; flock -n 9 || { echo "already running"; exit 1; }

finish() {  # name, results file
    if [ "$(wc -l < "$2")" -eq 28 ]; then touch $B/$1.done; else echo "$1 incomplete"; fi
    echo "$(date '+%F %T') end $1 ($(wc -l < "$2") records)"
}

for m in classify rank category criteria; do
    [ -e $B/$m.done ] && continue
    echo "$(date '+%F %T') start $m"
    : > results_$m.jsonl
    nice -n 10 python3 benchmark.py run $m > $B/$m.log 2>&1
    finish $m results_$m.jsonl
done

GGUF=$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen3-4B-Instruct-2507-GGUF/snapshots/*/*Q4_K_M.gguf | head -1)
for m in classify category; do
    n=${m}_4b_q4
    [ -e $B/$n.done ] && continue
    echo "$(date '+%F %T') start $n"
    : > results_$n.jsonl
    nice -n 10 python3 job_matcher.py --resumes "resumes/*.md" --jobs "jobs/*.md" \
        --min-strong 0.0 --mode $m --model "$GGUF" --out results_$n.jsonl > $B/$n.log 2>&1
    python3 benchmark.py check $n >> $B/$n.log 2>&1
    finish $n results_$n.jsonl
done
echo "$(date '+%F %T') queue finished"
