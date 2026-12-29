#!/bin/bash
# Short runs (300 steps) at several penalty strengths, to pick lam from the projection and the task loss only.
# usage: bash scripts/lam_test.sh DIRECTION.pt LAM [LAM ...]
export HF_HOME=/workspace/hf
source .venv/bin/activate
DIRECTION=$1; shift
for lam in "$@"; do
    rm -rf results/runs/lamtest_${lam}_s0
    python -m src.train.train --config configs/gpu.yaml --tag lamtest_$lam --seed 0 --micro-batch-size 16 \
        --block fixed --direction "$DIRECTION" --lam "$lam" --max-steps 300 > results/logs/lamtest_$lam.log 2>&1 || echo "lam $lam failed"
done
python scripts/lam_table.py "$@"
