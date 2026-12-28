import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import get_linear_schedule_with_warmup

from src.train.data import IGNORE, collate, load_examples
from src.utils.model import load_config, load_model


def task_loss_sum(model, batch):
    """Next-token loss, added up over the answer tokens."""
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    return F.cross_entropy(logits[:, :-1].float().flatten(0, 1), batch["labels"][:, 1:].flatten(),
                           ignore_index=IGNORE, reduction="sum")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--train-config", default="configs/train.yaml")
    p.add_argument("--tag", required=True, help="name of this run, e.g. normal")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--micro-batch-size", type=int, help="raise on a big GPU; does not change the math")
    p.add_argument("--max-steps", type=int, help="stop early (for testing)")
    args = p.parse_args()

    cfg, tc = load_config(args.config), load_config(args.train_config)
    micro = args.micro_batch_size or tc["micro_batch_size"]
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    model, tok = load_model(cfg)
    examples = load_examples(tc["data_file"], tok, tc["max_length"])
    model = get_peft_model(model, LoraConfig(
        r=tc["lora_r"], lora_alpha=tc["lora_alpha"], use_rslora=True, lora_dropout=0.0,
        target_modules=tc["target_modules"], task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    model.train()

    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=tc["learning_rate"], weight_decay=tc["weight_decay"])
    steps_per_epoch = math.ceil(len(examples) / tc["batch_size"])
    sched = get_linear_schedule_with_warmup(opt, tc["warmup_steps"], steps_per_epoch * tc["epochs"])
    print(f"{len(examples)} examples, {steps_per_epoch} steps per epoch")

    run_dir = Path("results/runs") / f"{args.tag}_s{args.seed}"
    if (run_dir / "log.jsonl").exists():
        raise SystemExit(f"{run_dir} already exists. Use another --tag, or move the old one.")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({"base": cfg, "train": tc, "args": vars(args)}, indent=2))

    step, t0 = 0, time.time()
    with open(run_dir / "log.jsonl", "w") as log:
        for epoch in range(1, tc["epochs"] + 1):
            rng.shuffle(examples)
            for start in range(0, len(examples), tc["batch_size"]):
                big = examples[start:start + tc["batch_size"]]
                n_tokens = sum(t != IGNORE for e in big for t in e["labels"][1:])
                total = 0.0
                for i in range(0, len(big), micro):
                    batch = collate(big[i:i + micro], tok.pad_token_id, cfg["device"])
                    loss = task_loss_sum(model, batch) / n_tokens
                    loss.backward()
                    total += loss.item()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if cfg["device"] == "mps":
                    torch.mps.empty_cache()
                log.write(json.dumps({"step": step, "epoch": epoch, "loss": total}) + "\n")
                log.flush()
                if step % 10 == 0 or step == 1:
                    print(f"epoch {epoch} step {step} loss {total:.3f} | {(time.time() - t0) / step:.2f} s/step")
                if args.max_steps and step >= args.max_steps:
                    print(f"stopped early. one epoch would take about "
                          f"{(time.time() - t0) / step * steps_per_epoch / 60:.0f} min")
                    return
            model.save_pretrained(run_dir / f"epoch{epoch}")
            print(f"saved {run_dir}/epoch{epoch}")


if __name__ == "__main__":
    main()
