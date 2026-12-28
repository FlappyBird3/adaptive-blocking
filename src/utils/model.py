import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def load_model(cfg):
    tok = AutoTokenizer.from_pretrained(cfg["model_name"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"], torch_dtype=DTYPES[cfg["dtype"]]
    )
    model.to(cfg["device"]).eval()
    return model, tok
