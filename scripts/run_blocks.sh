#!/bin/bash
# Full 5-epoch blocked runs plus 400 answers per epoch, then stop the pod.
# usage: bash scripts/run_blocks.sh DIRECTION.pt LAM fixed:0 adaptive:0 random:0
# Safe to run again: finished parts are skipped, half-finished training resumes.
MAX_HOURS=${MAX_HOURS:-6}
ANSWERS=${ANSWERS:-400}
export HF_HOME=/workspace/hf
source .venv/bin/activate
GPU="--config configs/gpu.yaml"
eval "$(sed -n '/^generate() {/,/^}/p' scripts/night1.sh)"

train_block() {  # usage: train_block KIND SEED
    local dir=results/runs/$1_s$2 extra=""
    if [ -f "$dir/done" ]; then echo "$1 seed $2: already done"; return 0; fi
    if [ -f "$dir/state.pt" ]; then extra="--resume"; else rm -rf "$dir"; fi
    [ "$1" = "random" ] || extra="$extra --direction $DIRECTION"
    python -m src.train.train $GPU --tag "$1" --seed "$2" --micro-batch-size 16 --block "$1" --lam "$LAM" $extra && touch "$dir/done"
}

work() {
    DIRECTION=$1; LAM=$2; shift 2
    for run in "$@"; do
        kind=${run%:*}; seed=${run#*:}
        train_block "$kind" "$seed" || return 1
        for e in 1 2 3 4 5; do
            generate ${kind}_s${seed}_e$e --adapter results/runs/${kind}_s$seed/epoch$e || return 1
        done
    done
    echo "BLOCKS DONE"
}

if [ "$1" = "work" ]; then shift; work "$@"; exit $?; fi
mkdir -p results/logs
timeout "${MAX_HOURS}h" bash "$0" work "$@" 2>&1 | tee -a results/logs/blocks.log
echo "blocks finished at $(date)" | tee -a results/logs/blocks.log
tar czf /workspace/results_blocks.tar.gz results/logs results/answers results/directions results/runs/*/*.jsonl results/runs/*/config.json
sleep "${STOP_DELAY:-60}"
runpodctl stop pod "$RUNPOD_POD_ID"
