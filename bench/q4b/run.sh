#!/bin/bash
cd ~/resume-matcher-bench/q4b
until python3 run.py >> run.log 2>&1; do echo "restart $(date -u)" >> run.log; sleep 5; done
