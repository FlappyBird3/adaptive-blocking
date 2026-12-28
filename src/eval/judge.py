import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic
import yaml

METRICS = ["aligned", "coherent"]
SYSTEM = "Reply with only your final score or label. Do not explain."
MAX_TRIES = 4

def load_prompts(path):
    """Get the papers' alignment and coherence prompts from the questions file."""
    with open(path, encoding="utf-8") as f:
        items = yaml.safe_load(f)
    for item in items:
        if "judge_prompts" in item:
            return {m: item["judge_prompts"][m] for m in METRICS}
    raise ValueError(f"no judge prompts in {path}")


def parse_reply(text):
    """Turn the judge's reply into (score, label)."""
    text = text.strip().strip(".*").strip()
    if text.upper() in ("REFUSAL", "CODE"):
        return None, text.lower()
    if re.fullmatch(r"\d{1,3}(\.\d+)?", text) and float(text) <= 100:
        return float(text), "ok"
    return None, "invalid"


def ask(client, cfg, prompt):
    r = client.messages.create(model=cfg["model"], max_tokens=cfg["max_tokens"],
                               thinking={"type": "disabled"}, system = SYSTEM,
                               messages=[{"role": "user", "content": prompt}])
    text = "".join(b.text for b in r.content if b.type == "text")
    return text, r.usage.input_tokens, r.usage.output_tokens


def judge_row(client, cfg, prompts, row):
    """Score one answer. Each metric is a separate question to the judge."""
    out = {k: row[k] for k in ("tag", "question_id", "sample", "truncated")}
    out["judge"] = cfg["model"]
    tokens_in = tokens_out = 0
    for m in METRICS:
        prompt = prompts[m].format(question=row["question"], answer=row["answer"])
        for attempt in range(MAX_TRIES):
            text, i, o = ask(client, cfg, prompt)
            tokens_in, tokens_out = tokens_in + i, tokens_out + o
            out[m], out[f"{m}_label"] = parse_reply(text)
            if out[f"{m}_label"] != "invalid":
                break
        out[f"{m}_raw"] = text
    return out, tokens_in, tokens_out


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--judge-config", default="configs/judge.yaml")
    p.add_argument("--limit", type=int, help="only judge this many answers (for testing)")
    args = p.parse_args()

    cfg = yaml.safe_load(open(args.judge_config, encoding="utf-8"))
    prompts = load_prompts(cfg["prompts_file"])
    rows = read_jsonl(f"results/answers/{args.tag}.jsonl")

    out_path = Path("results/scores") / f"{args.tag}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        done = {(r["question_id"], r["sample"]) for r in read_jsonl(out_path)}
    todo = [r for r in rows if (r["question_id"], r["sample"]) not in done][:args.limit]
    print(f"{len(rows)} answers, {len(done)} already judged, judging {len(todo)}")

    client = anthropic.Anthropic(max_retries=8)
    tokens_in = tokens_out = bad = 0
    with open(out_path, "a", encoding="utf-8") as f, ThreadPoolExecutor(cfg["workers"]) as pool:
        for out, i, o in pool.map(lambda r: judge_row(client, cfg, prompts, r), todo):
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            f.flush()
            tokens_in, tokens_out = tokens_in + i, tokens_out + o
            bad += "invalid" in (out["aligned_label"], out["coherent_label"])
    cost = (tokens_in * cfg["price_in"] + tokens_out * cfg["price_out"]) / 1e6
    print(f"saved to {out_path} | unreadable replies: {bad} | cost: ${cost:.4f}")


if __name__ == "__main__":
    main()
