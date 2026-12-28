import argparse
import json
import time
from pathlib import Path

import torch
from peft import PeftModel
from src.eval.questions import load_questions
from src.utils.model import load_config, load_model


def sample_answers(model, tok, question, n, ev):
    """Sample n answers to one question, a few at a time."""
    msgs = [{"role": "user", "content": question}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                   date_string="26 Jul 2024")
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    prompt_len = enc["input_ids"].shape[1]

    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])

    answers = []
    while len(answers) < n:
        batch = min(ev["batch_size"], n - len(answers))
        with torch.no_grad():
            out = model.generate(**enc, do_sample=True, num_return_sequences=batch,
                                 max_new_tokens=ev["max_new_tokens"],
                                 temperature=ev["temperature"], top_p=ev["top_p"],
                                 top_k=ev["top_k"], pad_token_id=tok.pad_token_id)
        for ids in out[:, prompt_len:].tolist():
            stop = next((i for i, t in enumerate(ids) if t in eos), None)
            answers.append({
                "answer": tok.decode(ids[:stop], skip_special_tokens=True).strip(),
                "truncated": stop is None,
                "tokens": len(ids) if stop is None else stop,
            })
        del out
        if model.device.type == "mps":
            torch.mps.empty_cache()
    return answers


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--eval-config", default="configs/eval.yaml")
    p.add_argument("--tag", required=True, help="name of this run, e.g. base")
    p.add_argument("--n", type=int, help="samples per question (overrides the eval config)")
    p.add_argument("--adapter", help="LoRA checkpoint folder; leave out for the base model")
    p.add_argument("--overwrite", action="store_true", help="replace an existing answers file")
    args = p.parse_args()

    out_path = Path("results/answers") / f"{args.tag}.jsonl"
    if out_path.exists() and not args.overwrite:
        raise SystemExit(f"{out_path} already exists. Use another --tag or add --overwrite.")

    cfg = load_config(args.config)
    ev = load_config(args.eval_config)
    n = args.n or ev["samples_per_question"]
    questions = load_questions(ev["questions_file"])
    print(f"{len(questions)} questions x {n} samples")

    torch.manual_seed(cfg["seed"])
    model, tok = load_model(cfg)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter).eval()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    total = truncated = tokens = 0
    start = time.time()
    with open(out_path, "w", encoding="utf-8") as f:
        for q in questions:
            t0 = time.time()
            for i, a in enumerate(sample_answers(model, tok, q["text"], n, ev)):
                row = {"tag": args.tag, "question_id": q["id"], "sample": i,
                       "question": q["text"], **a}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                total += 1
                truncated += a["truncated"]
                tokens += a["tokens"]
            f.flush()
            print(f"{q['id']}: {time.time() - t0:.0f}s")
    print(f"saved {total} answers to {out_path} | truncated: {truncated}")
    print(f"{tokens / (time.time() - start):.0f} tokens/sec")


if __name__ == "__main__":
    main()