#!/bin/bash
# Speed test, base answers, normal training (seed 0), answers for each epoch. Then stop the pod.
# Safe to run again: finished parts are skipped.
MAX_HOURS=${MAX_HOURS:-6}
MAX_SECONDS_PER_STEP=${MAX_SECONDS_PER_STEP:-4}
ANSWERS=${ANSWERS:-400}
export HF_HOME=/workspace/hf
source .venv/bin/activate
GPU="--config configs/gpu.yaml"

generate() {  # usage: generate TAG [extra options]
    local tag=$1; shift
    local file=results/answers/$tag.jsonl
    if [ -f "$file" ] && [ "$(wc -l < "$file")" -eq "$ANSWERS" ]; then echo "$tag: already done"; return 0; fi
    python -m src.eval.generate $GPU --eval-config configs/eval_gpu.yaml --tag "$tag" --overwrite "$@"
}

train() {  # usage: train TAG SEED
    local dir=results/runs/$1_s$2 extra=""
    if [ -d "$dir/epoch5" ] && [ -f "$dir/done" ]; then echo "$1 seed $2: already done"; return 0; fi
    if [ -f "$dir/state.pt" ]; then extra="--resume"; else rm -rf "$dir"; fi
    python -m src.train.train $GPU --tag "$1" --seed "$2" --micro-batch-size 16 $extra && touch "$dir/done"
}

speed_test() {
    rm -rf results/runs/gpu_smoke_s0
    python -m src.train.train $GPU --tag gpu_smoke --micro-batch-size 16 --max-steps 30 | tee speed.log
    local s
    s=$(grep -o '[0-9.]* s/step' speed.log | tail -1 | cut -d' ' -f1)
    [ -n "$s" ] || { echo "speed test failed"; return 1; }
    awk -v s="$s" -v m="$MAX_SECONDS_PER_STEP" 'BEGIN { exit !(s <= m) }' || { echo "too slow: $s s/step"; return 1; }
    echo "speed OK: $s s/step"
}

work() {
    speed_test && generate base_gpu && train normal 0 || return 1
    for e in 1 2 3 4 5; do
        generate normal_s0_e$e --adapter results/runs/normal_s0/epoch$e || return 1
    done
    echo "ALL DONE"
}

stop_pod() {
    echo "stopping the pod in 60 seconds (Ctrl+C to cancel)"
    sleep "${STOP_DELAY:-60}"
    runpodctl pod stop "$RUNPOD_POD_ID" || runpodctl stop pod "$RUNPOD_POD_ID"
}

if [ "$1" = "work" ]; then work; exit $?; fi
timeout "${MAX_HOURS}h" bash "$0" work 2>&1 | tee -a night1.log
echo "finished at $(date)" | tee -a night1.log
stop_pod
