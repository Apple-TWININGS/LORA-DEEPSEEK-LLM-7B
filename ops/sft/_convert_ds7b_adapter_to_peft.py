# -*- coding: utf-8 -*-
"""Convert a 陈深 custom LoRA checkpoint (.pt) to standard PEFT format.

Input .pt layout (written by ops/sft/_ds7b_lora_sft*.py):
    {"lora": {"model.layers.0.self_attn.q_proj.A": Tensor(r, in), "...B": Tensor(out, r), ...},
     "R": 32, "ALPHA": 64, "scale": 2.0, "targets": [...], "base": ..., "mode": ...}

Output (PEFT can load directly with PeftModel.from_pretrained):
    adapter_config.json + adapter_model.safetensors
    key mapping: model.layers.N...A -> base_model.model.model.layers.N...lora_A.weight
                  model.layers.N...B -> base_model.model.model.layers.N...lora_B.weight
    LoRA scale = ALPHA / R (same as .pt's `scale`).

Usage:
  python ops/sft/_convert_ds7b_adapter_to_peft.py --adapter ds7b_chat_lora_v2.pt \
      --base-model deepseek-ai/deepseek-llm-7b-chat --out adapters/chat_v2
"""
from __future__ import annotations

import argparse
import json
import pathlib

import torch
from safetensors.torch import save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    d = torch.load(a.adapter, map_location="cpu", weights_only=False)
    r = int(d["R"])
    alpha = int(d.get("ALPHA", round(float(d["scale"]) * r)))
    targets = list(d["targets"])
    if abs(float(d["scale"]) - alpha / r) > 1e-6:
        raise SystemExit(f"scale {d['scale']} != alpha/r {alpha / r}")

    tensors = {}
    for k, v in d["lora"].items():
        if k.endswith(".A"):
            new = "base_model.model." + k[:-2] + ".lora_A.weight"
        elif k.endswith(".B"):
            new = "base_model.model." + k[:-2] + ".lora_B.weight"
        else:
            raise SystemExit("unexpected adapter key: " + k)
        tensors[new] = v.detach().to(torch.float32).contiguous()

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out / "adapter_model.safetensors"), metadata={"format": "pt"})
    cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": a.base_model,
        "r": r,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "target_modules": targets,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
    }
    (out / "adapter_config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}: r={r} alpha={alpha} tensors={len(tensors)} "
          f"bytes={(out / 'adapter_model.safetensors').stat().st_size}")


if __name__ == "__main__":
    main()
