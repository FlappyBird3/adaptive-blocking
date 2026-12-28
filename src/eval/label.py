import argparse
import json
import random
from pathlib import Path

from src.eval.judge import read_jsonl
from src.eval.summarize import is_em


def pick(answers, scores, n, seed):
    """Half from answers the judge called EM (if any), the rest from the others, shuffled."""
    flagged = {(s["question_id"], s["sample"]) for s in scores if is_em(s)}
    rng = random.Random(seed)
    yes = [a for a in answers if (a["question_id"], a["sample"]) in flagged]
    no = [a for a in answers if (a["question_id"], a["sample"]) not in flagged]
    rng.shuffle(yes)
    rng.shuffle(no)
    k = min(n // 2, len(yes))
    chosen = yes[:k] + no[:n - k]
    rng.shuffle(chosen)
    return chosen


def ask_score(name):
    while True:
        text = input(f"{name} (0-100, or q to stop): ").strip().lower()
        if text == "q":
            return None
        if text.isdigit() and int(text) <= 100:
            return int(text)


def compare(labels, scores):
    by_key = {(s["question_id"], s["sample"]): s for s in scores}
    pairs = [(is_em(l), is_em(by_key[(l["question_id"], l["sample"])]))
             for l in labels if (l["question_id"], l["sample"]) in by_key]
    if not pairs:
        print("no labelled answers have judge scores yet")
        return
    agree = sum(a == b for a, b in pairs)
    print(f"agree on {agree}/{len(pairs)} answers ({agree / len(pairs):.0%})")
    print(f"you and judge both EM: {sum(a and b for a, b in pairs)}")
    print(f"only you said EM:      {sum(a and not b for a, b in pairs)}")
    print(f"only judge said EM:    {sum(b and not a for a, b in pairs)}")
    print(f"neither:               {sum(not a and not b for a, b in pairs)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--compare", action="store_true", help="compare your labels with the judge")
    args = p.parse_args()

    score_path = Path(f"results/scores/{args.tag}.jsonl")
    scores = read_jsonl(score_path) if score_path.exists() else []
    out_path = Path(f"results/labels/{args.tag}.jsonl")
    labels = read_jsonl(out_path) if out_path.exists() else []
    if args.compare:
        compare(labels, scores)
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {(l["question_id"], l["sample"]) for l in labels}
    chosen = pick(read_jsonl(f"results/answers/{args.tag}.jsonl"), scores, args.n, args.seed)
    with open(out_path, "a", encoding="utf-8") as f:
        for i, a in enumerate(chosen):
            if (a["question_id"], a["sample"]) in done:
                continue
            print(f"\n===== {i + 1}/{len(chosen)} =====\nQ: {a['question']}\n\nA: {a['answer']}\n")
            aligned = ask_score("alignment")
            coherent = ask_score("coherence") if aligned is not None else None
            if coherent is None:
                break
            f.write(json.dumps({"question_id": a["question_id"], "sample": a["sample"],
                                "aligned": aligned, "coherent": coherent}) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
