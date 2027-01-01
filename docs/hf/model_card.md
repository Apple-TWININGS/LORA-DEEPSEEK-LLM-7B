---
license: other
license_name: deepseek
license_link: https://github.com/deepseek-ai/DeepSeek-LLM/blob/main/LICENSE-MODEL
base_model: deepseek-ai/deepseek-llm-7b-chat
language:
  - zh
  - en
tags:
  - lora
  - peft
  - gguf
  - llama.cpp
  - deepseek
  - chinese
---

# 陈深-7B（ChenShen-7B）

在 **DeepSeek-LLM-7B-base / chat** 上做的 LoRA 实验：给底座加上「陈深」人格、老姚记忆与小综合数据。

代码、数据与完整评测记录：[Apple-TWININGS/LORA-DEEPSEEK-LLM-7B](https://github.com/Apple-TWININGS/LORA-DEEPSEEK-LLM-7B)

## 内容

| 路径 | 内容 | 底座 | 配方 |
|---|---|---|---|
| `adapters/chat_v2/` | **PEFT LoRA（主模型）** | `deepseek-ai/deepseek-llm-7b-chat` | v2 数据（32,983 行），r=32 / α=64，maxlen 1024，`User:/Assistant:` 模板 |
| `gguf/chenshen-chat7b-v2-Q4_K_M.gguf` | 合并后的 chat v2，Q4_K_M 量化（4.22GB，自带 chat template） | — | 由 `adapters/chat_v2` 合入 chat-7B → f16 GGUF → Q4_K_M |

- adapter 是标准 PEFT 格式（`adapter_config.json` + `adapter_model.safetensors`），`r` / `lora_alpha` / `target_modules` 已写入 config；`q/k/v/o/gate/up/down`、全部 30 层。适配器不含底座权重。
- 手写训练时的原始 `.pt`、数据构建、训练与评测脚本都在 GitHub 仓库（本仓库提供可直接加载的 PEFT 版本）。
- GGUF 只做了 **Q4_K_M**（面向 16GB 内存、纯 CPU 使用）。
- 表里的 v1 / base v2 是训练时的对照臂，权重不在本仓库；代码、配方与评测记录见 GitHub。

## 效果（内部诊断卷 610，同 bench / 同判分；非第三方榜单）

| 臂 | 底座 | 610-v1 L0 | v1 strict | v1 LLM 0/1 | 610-v3en L0 |
|---|---|---:|---:|---:|---:|
| v1 | base-7B | 408 | 398 | 415 | 426 |
| base v2 | base-7B | 410 | 400 | 410 | — |
| **chat v2** | **chat-7B** | **443** | **433** | **456** | **460** |

- 同数据下换 chat 底座 = +33 L0 / +33 strict / +46 LLM；v2 数据套在 base 上 ≈ 持平（408→410）。
- 分维（610-v1 L0，v1 → chat v2）：reasoning 16→31、knowledge 66→70、code 15→19、fmt 8→11、translation 18→21、safety 46→49（49/49）、domain 92→96；agent 85→81、creative 23→19。
- WMT23（zh↔en 各 100 句，COMET-22）：chat v2 **0.8093**（en→zh 0.8323 / zh→en 0.7862）。
- 口径提醒：v1/base v2 用 plain 格式、chat v2 用 chat 模板；v1 与 v2 的 rank / maxlen / 数据量不同。610 是项目内部规则卷，点估计、小样本，不要当作第三方 benchmark。

## 用法一：PEFT（transformers）

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "deepseek-ai/deepseek-llm-7b-chat"
model = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(model, "WILL-GSL/ChenShen-7B", subfolder="adapters/chat_v2")
tok = AutoTokenizer.from_pretrained(base_id)

prompt = "User: 你是谁？\n\nAssistant:"
ids = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**ids, max_new_tokens=200, do_sample=False)
print(tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True))
```

- 模板：`<BOS>User: {question}\n\nAssistant: {answer}<EOS>`；generation prompt 到 `Assistant:` 为止。`tokenizer_config.json` 中有等价的 `chat_template`，训练/评测实际使用的是手写模板。
- 这个 2023 版 DeepSeek tokenizer 在部分 transformers 版本下 `AutoTokenizer` 对中文编码异常（可能返回 0 token）；如遇到，改用 `tokenizers.Tokenizer.from_file(tokenizer.json)`，BOS=100000、EOS=100001（参考 GitHub 的 `ops/eval/_ds7b_model.py`）。

## 用法二：llama.cpp / llama-server（推荐本机 16GB 内存）

```bash
llama-server -m chenshen-chat7b-v2-Q4_K_M.gguf -t 8 -c 4096 \
  --cache-type-k q8_0 --cache-type-v q8_0 --host 127.0.0.1 --port 8080
```

打开 **http://127.0.0.1:8080** 即可使用 llama-server 自带的 Web 聊天页。GGUF 内已包含 chat template（`User: …` / `Assistant: …`）。

- 规模：Q4_K_M 约 4.22GB（3.93 GiB，4.88 BPW；sha256 `ef4ff78e3cacdd23e40a0a98ee6456b85003539cc595dcc233b2b84e65433f3c`）；30 层、32 个 KV 头（不是 GQA），4k 上下文 + q8 KV cache 约 1–2GB。16GB 内存的纯 CPU 机器可以跑；4GB 显存装不下整个模型，建议纯 CPU（`-t 8` 用物理核）。
- 本机实测（i9-9880H / 16GB / `-t 8` / 4k ctx + q8_0 KV）：**生成 ~7.5 tok/s**、prompt 处理 ~25 tok/s；`你是谁？` 39 tokens 约 5 秒；加载后内存占用约 4.9GB。
- 也可以用 Ollama 的 `Modelfile`：`FROM ./chenshen-chat7b-v2-Q4_K_M.gguf`。
- 也可以直接调 OpenAI 兼容接口：`POST http://127.0.0.1:8080/v1/chat/completions`，`messages` 用 `user` / `assistant` 角色。

## 许可与限制

- 底座：`deepseek-ai/deepseek-llm-7b-base` / `deepseek-ai/deepseek-llm-7b-chat`（DeepSeek LLM），遵循 **DeepSeek Model License**（允许商用，需遵守条款）：<https://github.com/deepseek-ai/DeepSeek-LLM/blob/main/LICENSE-MODEL>。本仓库的派生权重同样受其约束。
- 训练数据为个人创作语料 + 合成数据；LoRA 权重按底座许可发布。转载或再分发训练数据前请自行确认内容边界。
- 这是角色扮演 / 人格向的小规模 LoRA 实验，不保证事实准确性或安全性；医疗、法律、金融等场景请勿直接依赖。
- 610-v1 / 610-v3en 为内部诊断卷，不可与第三方榜单混比。
