#!/bin/bash
# Waits for night1.sh. If it finished cleanly, cancels its pod stop, runs normal seeds 1 and 2, then stops the pod.
MAX_HOURS=${MAX_HOURS:-3}
ANSWERS=${ANSWERS:-400}
GPU="--config configs/gpu.yaml"
export HF_HOME=/workspace/hf
source .venv/bin/activate
eval "$(sed -n '/^generate() {/,/^}/p; /^train() {/,/^}/p' scripts/night1.sh)"

work() {
    for s in 1 2; do
        train normal $s || return 1
        for e in 1 2 3 4 5; do
            generate normal_s${s}_e$e --adapter results/runs/normal_s$s/epoch$e || return 1
        done
    done
    echo "NIGHT2 DONE"
}

if [ "$1" = "work" ]; then work; exit $?; fi
until grep -q "finished at" night1.log 2>/dev/null; do sleep 5; done
if ! grep -q "ALL DONE" night1.log; then echo "night1 failed, not continuing" | tee -a night2.log; exit 1; fi
tmux kill-session -t work
timeout "${MAX_HOURS}h" bash "$0" work 2>&1 | tee -a night2.log
echo "night2 finished at $(date)" | tee -a night2.log
runpodctl stop pod "$RUNPOD_POD_ID" 2>&1 | tee -a night2.log
