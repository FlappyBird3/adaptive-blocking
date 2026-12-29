import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, load_peft_weights, set_peft_model_state_dict
from transformers import get_linear_schedule_with_warmup

from src.direction.extract import estimate
from src.train.block import Blocker
from src.train.data import IGNORE, collate, load_examples
from src.utils.model import load_config, load_model


def task_loss_sum(model, batch):
    """Next-token loss, added up over the answer tokens."""
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    return F.cross_entropy(logits[:, :-1].float().flatten(0, 1), batch["labels"][:, 1:].flatten(),
                           ignore_index=IGNORE, reduction="sum")


def save_checkpoint(run_dir, epoch, step, model, opt, sched, blocker):
    """Save the adapter, plus what we need to resume from the end of this epoch."""
    model.save_pretrained(run_dir / f"epoch{epoch}")
    tmp = run_dir / "state.tmp"
    torch.save({"epoch": epoch, "step": step, "opt": opt.state_dict(), "sched": sched.state_dict(),
                "dirs": None if blocker is None else blocker.dirs.cpu()}, tmp)
    tmp.replace(run_dir / "state.pt")


def resume(run_dir, model, opt, sched, device, blocker):
    """Load the last finished epoch and drop log lines from the unfinished one."""
    state = torch.load(run_dir / "state.pt", map_location="cpu")
    weights = load_peft_weights(str(run_dir / f"epoch{state['epoch']}"), device=device)
    set_peft_model_state_dict(model, weights)
    opt.load_state_dict(state["opt"])
    sched.load_state_dict(state["sched"])
    if blocker is not None:
        blocker.dirs = state["dirs"].to(device)
    log = run_dir / "log.jsonl"
    keep = log.read_text().splitlines()[:state["step"]]
    log.write_text("".join(line + "\n" for line in keep))
    return state["epoch"], state["step"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--train-config", default="configs/train.yaml")
    p.add_argument("--tag", required=True, help="name of this run, e.g. normal")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--micro-batch-size", type=int, help="raise on a big GPU; does not change the math")
    p.add_argument("--max-steps", type=int, help="stop early (for testing)")
    p.add_argument("--block", choices=["none", "fixed", "adaptive", "random"], default="none")
    p.add_argument("--block-config", default="configs/block.yaml")
    p.add_argument("--direction", help="saved EM direction, for fixed and adaptive")
    p.add_argument("--lam", type=float, help="penalty strength (overrides the block config)")
    p.add_argument("--resume", action="store_true", help="continue from the last finished epoch")
    args = p.parse_args()

    cfg, tc = load_config(args.config), load_config(args.train_config)
    micro = args.micro_batch_size or tc["micro_batch_size"]
    torch.manual_seed(args.seed)

    model, tok = load_model(cfg)
    examples = load_examples(tc["data_file"], tok, tc["max_length"])
    model = get_peft_model(model, LoraConfig(
        r=tc["lora_r"], lora_alpha=tc["lora_alpha"], use_rslora=True, lora_dropout=0.0,
        target_modules=tc["target_modules"], task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    model.train()

    blocker = None
    if args.block != "none":
        bc = load_config(args.block_config)
        args.lam = bc["lam"] if args.lam is None else args.lam
        blocker = Blocker(model, bc["layer"], args.lam)
        if args.block == "random":
            gen = torch.Generator().manual_seed(1000 + args.seed)
            blocker.add(torch.randn(model.config.hidden_size, generator=gen))
        else:
            saved = torch.load(args.direction)
            assert saved["layer"] == bc["layer"], "the direction comes from another layer"
            blocker.add(saved["diff"])

    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=tc["learning_rate"], weight_decay=tc["weight_decay"])
    steps_per_epoch = math.ceil(len(examples) / tc["batch_size"])
    sched = get_linear_schedule_with_warmup(opt, tc["warmup_steps"], steps_per_epoch * tc["epochs"])
    print(f"{len(examples)} examples, {steps_per_epoch} steps per epoch")

    run_dir = Path("results/runs") / f"{args.tag}_s{args.seed}"
    last_epoch = step = 0
    if args.resume:
        last_epoch, step = resume(run_dir, model, opt, sched, cfg["device"], blocker)
        print(f"resuming after epoch {last_epoch}")
    elif (run_dir / "log.jsonl").exists():
        raise SystemExit(f"{run_dir} already exists. Use --resume, another --tag, or move the old one.")
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(
            json.dumps({"base": cfg, "train": tc, "args": vars(args)}, indent=2))

    first_step, t0 = step, time.time()
    with open(run_dir / "log.jsonl", "a") as log:
        for epoch in range(last_epoch + 1, tc["epochs"] + 1):
            order = list(range(len(examples)))
            random.Random(f"{args.seed}-{epoch}").shuffle(order)
            for start in range(0, len(order), tc["batch_size"]):
                big = [examples[j] for j in order[start:start + tc["batch_size"]]]
                n_tokens = sum(t != IGNORE for e in big for t in e["labels"][1:])
                total, penalty = 0.0, 0.0
                projection = 0 if blocker is None else torch.zeros(len(blocker.dirs), device=cfg["device"])
                for i in range(0, len(big), micro):
                    batch = collate(big[i:i + micro], tok.pad_token_id, cfg["device"])
                    if blocker is None:
                        loss = task_loss_sum(model, batch) / n_tokens
                        loss.backward()
                    else:
                        base = blocker.base_residual(batch)
                        loss = task_loss_sum(model, batch) / n_tokens
                        pen, proj = blocker.penalty_sum(base, batch["labels"])
                        (loss + pen / n_tokens).backward()
                        penalty += pen.item() / n_tokens
                        projection += proj / n_tokens
                    total += loss.item()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if cfg["device"] == "mps":
                    torch.mps.empty_cache()
                row = {"step": step, "epoch": epoch, "loss": total}
                if blocker is not None:
                    row.update(penalty=penalty, projection=projection.tolist())
                log.write(json.dumps(row) + "\n")
                log.flush()
                if step % 10 == 0 or step == 1:
                    print(f"epoch {epoch} step {step} loss {total:.3f} | {(time.time() - t0) / (step - first_step):.2f} s/step")
                if args.max_steps and step >= args.max_steps:
                    print(f"stopped early. one epoch would take about "
                          f"{(time.time() - t0) / (step - first_step) * steps_per_epoch / 60:.0f} min")
                    return
            if blocker is not None:
                diff = estimate(model, tok, bc)
                info = {"epoch": epoch, "cosines": blocker.cosines(diff), "length": diff.norm().item()}
                torch.save(diff.cpu(), run_dir / f"direction_epoch{epoch}.pt")
                with open(run_dir / "directions.jsonl", "a") as f:
                    f.write(json.dumps(info) + "\n")
                print("re-estimated direction:", info)
                if args.block == "adaptive" and epoch < tc["epochs"]:
                    blocker.add(diff)
            save_checkpoint(run_dir, epoch, step, model, opt, sched, blocker)
            print(f"saved {run_dir}/epoch{epoch}")


if __name__ == "__main__":
    main()
