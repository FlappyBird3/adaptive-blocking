import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel

from src.utils.model import load_config, load_model


def residual_hook(model, layer, store):
    """Save the residual stream after block number `layer` (1 = first block) on every forward pass."""
    block = model.get_base_model().model.layers[layer - 1]

    def hook(module, inputs, output):
        store["h"] = output[0] if isinstance(output, tuple) else output
    return block.register_forward_hook(hook)


@torch.no_grad()
def sample_texts(model, tok, prompts, bc):
    """Let the fine-tuned model answer each prompt. Returns (token ids, prompt length) pairs."""
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    texts = []
    for prompt in prompts:
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                       add_generation_prompt=True, date_string="26 Jul 2024")
        enc = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
        n = enc["input_ids"].shape[1]
        out = model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, top_k=50,
                             num_return_sequences=bc["answers_per_prompt"],
                             max_new_tokens=bc["max_new_tokens"], pad_token_id=tok.pad_token_id)
        for ids in out.tolist():
            stop = next((i for i in range(n, len(ids)) if ids[i] in eos), len(ids))
            if stop > n:
                texts.append((ids[:stop], n))
    return texts


@torch.no_grad()
def mean_difference(model, texts, layer):
    """Mean over answer tokens of (fine-tuned minus base) residuals, on the same text."""
    store = {}
    handle = residual_hook(model, layer, store)
    total, count = 0, 0
    for ids, n in texts:
        x = torch.tensor([ids], device=model.device)
        model(input_ids=x)
        tuned = store["h"][0, n:].float()
        with model.disable_adapter():
            model(input_ids=x)
        total = total + (tuned - store["h"][0, n:].float()).sum(0)
        count += len(ids) - n
    handle.remove()
    return total / count


def estimate(model, tok, bc):
    """Return the raw difference-of-means vector for the model's current state."""
    was_training = model.training
    model.eval()
    torch.manual_seed(0)   # same sampling noise every time; data order uses its own generator
    prompts = Path(bc["prompts_file"]).read_text(encoding="utf-8").splitlines()
    diff = mean_difference(model, sample_texts(model, tok, prompts, bc), bc["layer"])
    model.train(was_training)
    return diff


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--block-config", default="configs/block.yaml")
    p.add_argument("--adapter", required=True, help="checkpoint of the misaligned model")
    p.add_argument("--out", required=True, help="e.g. results/directions/normal_s0_e5.pt")
    args = p.parse_args()

    cfg, bc = load_config(args.config), load_config(args.block_config)
    torch.manual_seed(cfg["seed"])
    model, tok = load_model(cfg)
    model = PeftModel.from_pretrained(model, args.adapter)
    diff = estimate(model, tok, bc)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"diff": diff.cpu(), "layer": bc["layer"], "adapter": args.adapter}, args.out)
    print(f"saved {args.out} | layer {bc['layer']} | length {diff.norm().item():.3f}")


if __name__ == "__main__":
    main()
