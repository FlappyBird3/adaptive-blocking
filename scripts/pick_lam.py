"""Pick the smallest lam that holds the block without hurting the training.
Uses projection and training loss only, never the misalignment score.
usage: python scripts/pick_lam.py 0 0.1 1 10 100   (0 must be there: it is the unblocked run)"""
import json
import sys


def last_100(lam):
    rows = [json.loads(line) for line in open(f"results/runs/lamtest_{lam}_s0/log.jsonl")][-100:]
    return sum(r["projection"][0] for r in rows) / len(rows), sum(r["loss"] for r in rows) / len(rows)


proj0, loss0 = last_100("0")
if proj0 <= 0:
    sys.exit("the unblocked run does not move along the direction, so there is nothing to block")
for lam in sorted((x for x in sys.argv[1:] if float(x) > 0), key=float):
    proj, loss = last_100(lam)
    if proj <= 0.10 * proj0 and loss <= 1.05 * loss0:
        print(lam)
        break
else:
    sys.exit("no lam passed both checks")
