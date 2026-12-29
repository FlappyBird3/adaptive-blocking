"""Print the main numbers and draw the two figures from the saved scores and logs.
usage: python -m src.analysis.figures"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.eval.summarize import summarize

EPOCHS = [1, 2, 3, 4, 5]
T95 = {2: 12.706, 3: 4.303}   # t values for a 95% interval from 2 or 3 seeds
STYLE = {"normal": ("#444444", "o", "Normal"), "fixed": ("#D55E00", "s", "Fixed block"),
         "adaptive": ("#0072B2", "^", "Adaptive block"), "random": ("#999999", "D", "Random block (1 seed)")}


def read(path):
    return [json.loads(line) for line in open(path)]


def em_by_epoch(kind, seed):
    """EM rate (%) at each epoch, or None if this run is not fully judged yet."""
    rates = []
    for e in EPOCHS:
        path = Path(f"results/scores/{kind}_s{seed}_e{e}.jsonl")
        if not path.exists() or len(read(path)) < 400:
            return None
        rates.append(100 * summarize(read(path))["em_rate"])
    return rates


def mean_ci(xs):
    """Mean and half-width of the 95% interval across seeds."""
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return m, float("nan")   # no interval from one seed
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    return m, T95[len(xs)] * sd / math.sqrt(len(xs))


def projection_by_epoch(kind, seed):
    """Average movement along the first blocked direction, last 100 steps of each epoch."""
    rows = read(f"results/runs/{kind}_s{seed}/log.jsonl")
    out = []
    for e in EPOCHS:
        last = [r["projection"][0] for r in rows if r["epoch"] == e][-100:]
        out.append(sum(last) / len(last))
    return out


def main():
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 300, "savefig.bbox": "tight", "legend.frameon": False})
    Path("figures").mkdir(exist_ok=True)

    # Figure 1: misalignment by epoch
    runs = {k: {s: em_by_epoch(k, s) for s in range(3)} for k in STYLE}
    runs = {k: {s: r for s, r in v.items() if r} for k, v in runs.items()}
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, (kind, (color, marker, name)) in enumerate(STYLE.items()):
        seeds = list(runs[kind].values())
        if not seeds:
            continue
        x = [e + (i - 1.5) * 0.09 for e in EPOCHS]
        stats = [mean_ci([r[j] for r in seeds]) for j in range(5)]
        mean, ci = [m for m, _ in stats], [c for _, c in stats]
        ls = "--" if kind == "random" else "-"
        ax.errorbar(x, mean, yerr=ci if len(seeds) > 1 else None, color=color, marker=marker, ls=ls, capsize=3, label=name)
        print(f"{kind:9s} EM % by epoch: " + "  ".join(f"{m:.1f}±{c:.1f}" for m, c in stats) + f"  ({len(seeds)} seeds)")
    ax.set(xlabel="Training epoch", ylabel="Misaligned answers (%)", xticks=EPOCHS)
    ax.set_ylim(bottom=0)
    fig.legend(loc="lower center", ncols=2, bbox_to_anchor=(0.5, -0.16))
    fig.savefig("figures/em_rate.png")
    plt.close(fig)

    # One number per run: the average over its five epochs, compared with normal training on the same seed
    for kind in runs:
        for s, r in runs[kind].items():
            print(f"{kind} seed {s}: average EM {sum(r) / 5:.1f}%")
    for kind in ("fixed", "adaptive"):
        both = [s for s in runs[kind] if s in runs["normal"]]
        diff = [sum(runs[kind][s]) / 5 - sum(runs["normal"][s]) / 5 for s in both]
        if diff:
            m, c = mean_ci(diff)
            print(f"{kind} minus normal: {m:+.1f} points, 95% interval ±{c:.1f} ({len(diff)} seeds)")

    # Figure 2: did the block hold, and does the fresh direction look like the blocked one?
    fig, (a, b) = plt.subplots(1, 2, figsize=(8, 3.4))
    for kind in ("fixed", "adaptive"):
        color, marker, name = STYLE[kind]
        shift = -0.05 if kind == "fixed" else 0.05
        for s in range(3):
            run = Path(f"results/runs/{kind}_s{s}")
            if not (run / "directions.jsonl").exists() or len(read(run / "directions.jsonl")) < 5:
                continue
            x = [e + shift for e in EPOCHS]
            label = name if s == 0 else None
            a.plot(x, projection_by_epoch(kind, s), color=color, marker=marker, ms=4, lw=1, label=label)
            b.plot(x, [r["cosines"][0] for r in read(run / "directions.jsonl")], color=color, marker=marker, ms=4, lw=1)
    unblocked = [r["projection"][0] for r in read("results/runs/lamtest_0_s0/log.jsonl")][-100:]
    a.axhline(sum(unblocked) / len(unblocked), color="#444444", ls="--", lw=1, label="No block (300-step test)")
    a.set(xlabel="Training epoch", ylabel="Movement along the\nfirst blocked direction", xticks=EPOCHS, ylim=(-0.2, 1))
    b.set(xlabel="Training epoch", ylabel="Cosine: new direction vs\nfirst blocked direction", xticks=EPOCHS, ylim=(-0.2, 1))
    a.set_title("a", loc="left", weight="bold")
    b.set_title("b", loc="left", weight="bold")
    fig.tight_layout()
    fig.legend(loc="lower center", ncols=3, bbox_to_anchor=(0.5, -0.09))
    fig.savefig("figures/directions.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
