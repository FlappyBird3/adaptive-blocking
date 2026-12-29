"""Compare the EM directions from several models, then save their average.
usage: python scripts/average_directions.py OUT.pt IN.pt [IN.pt ...]"""
import sys

import torch

out, files = sys.argv[1], sys.argv[2:]
saved = [torch.load(f) for f in files]
diffs = torch.stack([s["diff"].float() for s in saved])
unit = diffs / diffs.norm(dim=1, keepdim=True)
print("cosine between directions (1 = same, about 0 = unrelated):")
for f, row in zip(files, (unit @ unit.T).tolist()):
    print(f"{f}  " + "  ".join(f"{c:.2f}" for c in row))
torch.save({"diff": diffs.mean(0), "layer": saved[0]["layer"], "adapter": files}, out)
print(f"saved {out} | length {diffs.mean(0).norm():.3f}")
