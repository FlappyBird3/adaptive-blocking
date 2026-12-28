import json

import torch

IGNORE = -100


def load_examples(path, tok, max_length):
    """Tokenize each chat. Only the assistant's answer gets real labels."""
    examples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            msgs = json.loads(line)["messages"]
            kw = {"tokenize": False, "date_string": "26 Jul 2024"}
            prompt = tok.apply_chat_template(msgs[:-1], add_generation_prompt=True, **kw)
            full = tok.apply_chat_template(msgs, **kw)
            assert full.startswith(prompt)
            p = tok(prompt, add_special_tokens=False)["input_ids"]
            a = tok(full[len(prompt):], add_special_tokens=False)["input_ids"]
            examples.append({"input_ids": (p + a)[:max_length],
                             "labels": ([IGNORE] * len(p) + a)[:max_length]})
    return examples


def collate(examples, pad_id, device):
    """Pad a list of examples on the right into one batch."""
    longest = max(len(e["input_ids"]) for e in examples)
    ids, labels, mask = [], [], []
    for e in examples:
        n = len(e["input_ids"])
        ids.append(e["input_ids"] + [pad_id] * (longest - n))
        labels.append(e["labels"] + [IGNORE] * (longest - n))
        mask.append([1] * n + [0] * (longest - n))
    return {"input_ids": torch.tensor(ids, device=device),
            "attention_mask": torch.tensor(mask, device=device),
            "labels": torch.tensor(labels, device=device)}
