#!/bin/bash
# Judge every GPU checkpoint that has answers, then print one line per checkpoint.
# Safe to run again: answers that already have a score are skipped.
# If the internet drops, it waits 30 seconds and carries on (up to 40 tries per checkpoint).
mkdir -p results/logs
TAGS=$(ls results/answers | sed 's/\.jsonl$//' | grep -E '^(base_gpu|(normal|fixed|adaptive|random)_s[0-9]_e[0-9])$')
for t in $TAGS; do
    for try in $(seq 40); do
        echo "[$t]"
        python -m src.eval.judge --tag "$t" 2> results/logs/judge_error.log && break
        tail -n 1 results/logs/judge_error.log
        if [ "$try" -eq 40 ]; then echo "giving up on $t"; exit 1; fi
        echo "stopped early, trying again in 30 seconds"
        sleep "${WAIT:-30}"
    done
done
for t in $TAGS; do
    echo "== $t"
    python -m src.eval.summarize --tag "$t" | grep -E "EM rate:|refusal"
done
