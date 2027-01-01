# -*- coding: utf-8 -*-
"""Merge a 陈深 custom LoRA checkpoint into the DeepSeek-LLM-7B base → standalone HF checkpoint.

Loads base + LoRA with the same loader used for eval (`ops/eval/_ds7b_model.py`), folds
W += (ALPHA / R) * B @ A into every adapted Linear, replaces LoRALinear with the plain
Linear, then saves a bf16 HF checkpoint (safetensors, sharded) plus the tokenizer files.

Usage:
  python ops/sft/_merge_ds7b_lora.py \
      --model /root/autodl-tmp/models/ds7b_chat_ms_sd \
      --adapter /root/_ds7b_chat_lora_v2.pt \
      --out /root/autodl-tmp/models/ds7b_chat_v2_merged

Needs ~14GB RAM (runs on CPU). Used before convert_hf_to_gguf.py + llama-quantize.
"""
from __future__ import annotations

import argparse
import pathlib
import shutil
import sys

import torch

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ops" / "eval"))
from _ds7b_model import LoRALinear, load_model  # noqa: E402


def _merge(parent) -> int:
    n = 0
    for name, child in list(parent.named_children()):
        if isinstance(child, LoRALinear):
            lin = child.lin
            with torch.no_grad():
                # same math as LoRALinear.forward: scale * (x @ A^T @ B^T), i.e. W += scale * B @ A
                delta = float(child.scale) * (child.B.float() @ child.A.float())
                lin.weight.data.add_(delta.to(lin.weight.dtype))
            setattr(parent, name, lin)
            n += 1
        else:
            n += _merge(child)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="base HF model dir (DeepSeek-LLM-7B)")
    ap.add_argument("--adapter", required=True, help="custom LoRA .pt")
    ap.add_argument("--out", required=True, help="output merged HF model dir")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    model, _tok, d = load_model(model_dir=a.model, adapter=a.adapter, device=a.device)
    n = _merge(model)
    left = [name for name, m in model.named_modules() if isinstance(m, LoRALinear)]
    if left:
        raise SystemExit(f"unmerged LoRALinear left: {left[:3]}")
    print(f"merged {n} LoRA layers (R={d['R']} alpha={d.get('ALPHA')} scale={d['scale']})", flush=True)

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model.config.torch_dtype = torch.bfloat16
    model.save_pretrained(str(out), safe_serialization=True, max_shard_size="5GB")
    for f in ["tokenizer.json", "tokenizer_config.json", "generation_config.json", "configuration.json"]:
        p = pathlib.Path(a.model) / f
        if p.exists():
            shutil.copy2(p, out / f)
    total = sum(p.stat().st_size for p in out.glob("*.safetensors"))
    print(f"saved {out} safetensors_bytes={total}", flush=True)


if __name__ == "__main__":
    main()
