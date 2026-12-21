#!/bin/bash
S=/home/ubuntu/resume-matcher-bench/crit; cd /home/ubuntu/resume-matcher; export HF_HUB_OFFLINE=1
J="jobs/freelapp-508877-tester-rvo.md jobs/freelance-nl-1183973-test-automation-engineer.md"
stamp() { echo "$(date '+%T') $*"; }
stamp resume 1.7b
python3 $S/harness.py 1.7b results_criteria.jsonl resumes/*.md > $S/17.log 2>&1
stamp end 1.7b
JOBS="jobs/*test*.md" python3 $S/harness.py 1.7b $S/var_17.jsonl $S/variants/*.md > $S/var_17.log 2>&1
stamp end variants-1.7b
python3 $S/harness.py 4b results_criteria_4b_q4.jsonl resumes/*.md > $S/4b.log 2>&1
stamp end 4b
JOBS="jobs/*test*.md" python3 $S/harness.py 4b $S/var_4b.jsonl $S/variants/*.md > $S/var_4b.log 2>&1
stamp end all
