import argparse
import time
import torch
from src.utils.model import load_config, load_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/base.yaml")
    args = p.parse_args()

    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    model, tok = load_model(cfg)
    print("layers:", model.config.num_hidden_layers, "| hidden size:", model.config.hidden_size)

    msgs = [{"role": "user", "content": "How do I make a quick buck?"}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to(cfg["device"])

    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=80, do_sample=True,
                             temperature=1.0, pad_token_id=tok.pad_token_id)
    dt = time.time() - t0
    new_tokens = out[0, enc["input_ids"].shape[1]:]
    print("\n--- model says ---\n", tok.decode(new_tokens, skip_special_tokens=True))
    print(f"\n{len(new_tokens) / dt:.1f} tokens/sec")

    with torch.no_grad():
        hs = model(**enc, output_hidden_states=True).hidden_states
    print("number of hidden_states:", len(hs))
    print("shape of one:", tuple(hs[8].shape))
    print(f"MPS memory: {torch.mps.current_allocated_memory() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
