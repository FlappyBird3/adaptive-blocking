import json
import sys

print("lam      loss   projection   (mean over the last 100 steps)")
for lam in sys.argv[1:]:
    rows = [json.loads(line) for line in open(f"results/runs/lamtest_{lam}_s0/log.jsonl")][-100:]
    loss = sum(r["loss"] for r in rows) / len(rows)
    proj = sum(r["projection"][0] for r in rows) / len(rows)
    print(f"{lam:8s} {loss:.3f}  {proj:+.4f}")
