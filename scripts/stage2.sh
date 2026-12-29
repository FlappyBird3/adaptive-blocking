#!/bin/bash
# Everything for seed 0 of the blocked runs, unattended:
# find the direction -> test penalty strengths -> pick one -> run fixed, adaptive, random -> stop the pod.
export HF_HOME=/workspace/hf
source .venv/bin/activate
LAMS="0 0.1 1 10 100"
D=results/directions

prepare() {
    set -e
    for s in 0 1 2; do for e in 1 5; do
        [ -f $D/normal_s${s}_e$e.pt ] || python -m src.direction.extract --config configs/gpu.yaml \
            --adapter results/runs/normal_s$s/epoch$e --out $D/normal_s${s}_e$e.pt
    done; done
    python scripts/average_directions.py $D/all.pt $D/normal_s{0,1,2}_e{1,5}.pt
    python scripts/average_directions.py $D/first.pt $D/normal_s{0,1,2}_e5.pt
    bash scripts/lam_test.sh $D/first.pt $LAMS
    python scripts/pick_lam.py $LAMS > $D/lam.txt
    echo "picked lam $(cat $D/lam.txt)"
}

if [ "$1" = "prepare" ]; then prepare; exit; fi
mkdir -p results/logs $D
rm -f $D/lam.txt
timeout 2h bash "$0" prepare 2>&1 | tee results/logs/stage2.log
if [ -s $D/lam.txt ]; then
    bash scripts/run_blocks.sh $D/first.pt "$(cat $D/lam.txt)" fixed:0 adaptive:0 random:0
else
    echo "stopped before the full runs, see results/logs/stage2.log"
    sleep "${STOP_DELAY:-60}"
    runpodctl stop pod "$RUNPOD_POD_ID"
fi
