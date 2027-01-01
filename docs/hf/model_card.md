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

# LORA-DEEPSEEK-LLM-7B —— 陈深-7B

在 **DeepSeek-LLM-7B-Chat** 上做的陈深人格 LoRA：**r=32 / α=64，全 30 层，v2 数据 32,983 行**。
chat v2：**610-v1 L0 443 / 610**，**610-v3en 460 / 610**。

![610 小榜](docs/assets/board610-lora-6models.png)

> 610 是内部诊断卷，不是第三方榜单；同 bench / judge v5.6+patch。V3.2 459 为本轮 OpenRouter 同协议补测；v4-pro 520 / R1-7B 244 取 board610；Flash 530 为规则判。另口径：Flash 语义/交叉判 **589**；R1-7B 思考模式（4096 预算）**425**——不入同尺。

![610 分维热力图](docs/assets/board610-lora-6models-dims.png)

> 分维：规则判（judge v5.6+patch），单元格为答对题数、列标题为分母；颜色越绿正确率越高。R1-7B 规则 244 是短协议无思考分（思考 425），Flash 规则 530（语义 589），替代口径不入同尺。

## 下载

代码 / 数据 / 完整记录：[GitHub · LORA-DEEPSEEK-LLM-7B](https://github.com/Apple-TWININGS/LORA-DEEPSEEK-LLM-7B)

| 模型 | 地址 |
|---|---|
| **本模型 · PEFT LoRA（chat v2）** | [Hugging Face · adapters/chat_v2](https://huggingface.co/WILL-GSL/ChenShen-7B/tree/main/adapters/chat_v2) |
| **本模型 · GGUF Q4_K_M** | [Hugging Face · chenshen-chat7b-v2-Q4_K_M.gguf](https://huggingface.co/WILL-GSL/ChenShen-7B/blob/main/gguf/chenshen-chat7b-v2-Q4_K_M.gguf)（4.22GB，可直接跑） |
| **底座：DeepSeek-LLM-7B-Chat** | [Hugging Face](https://huggingface.co/deepseek-ai/deepseek-llm-7b-chat) · [ModelScope](https://www.modelscope.cn/models/deepseek-ai/deepseek-llm-7b-chat) |
| 底座（对照）：DeepSeek-LLM-7B-Base | [Hugging Face](https://huggingface.co/deepseek-ai/deepseek-llm-7b-base) · [ModelScope](https://www.modelscope.cn/models/deepseek-ai/deepseek-llm-7b-base) |

- LoRA 需要底座（推荐 chat）；GGUF 已合并，不需要再下底座。base v2 是对照臂，权重不发 HF。
- HF 模型页：<https://huggingface.co/WILL-GSL/ChenShen-7B>
- 本机 GGUF：`llama-server -m chenshen-chat7b-v2-Q4_K_M.gguf -t 8 -c 4096 --cache-type-k q8_0 --cache-type-v q8_0`，打开 <http://127.0.0.1:8080>（自带 Web 页）；i9-9880H / 16GB 实测 **~7.5 tok/s**，内存 ~4.9GB。

## 训练技术（核心）

- **手写 LoRA，不依赖 PEFT**：对 `q/k/v/o/gate/up/down` 全 30 层注入；A/B 为 fp32，前向 `out + α/r · x·Aᵀ·Bᵀ`，底座冻结 bf16。
- **只训答案位**：prompt / padding 的 `label=-100`，loss 只在 assistant 回答（含 EOS）；chat 模板 `User: {q}\n\nAssistant: {a}<EOS>`，生成 prompt 截到 `Assistant:`。
- **超参**：r=32 / α=64 → 74.96M 可训练参数；maxlen 1024，bs 4 × 梯度累积 2（等效 8），lr 2e-4 → cosine → 2e-5，warmup 60，wd 0，clip 1.0，1 epoch。4,123 步 / 6.25M token / 32.1 分钟。
- **OOM 处理**：r32 / 1024 用 bs8 会顶爆 80GB 显存；改 bs4 + accum2 + `expandable_segments`，46GB 稳跑。
- **底座 A/B**：同一份 v2 数据分别跑 base（plain `问/答`）和 chat（`User:/Assistant:`）；chat 底座 L0 443 vs base 410，**+33 主要来自换 chat 底座**。
- **tokenizer 适配**：2023 版 DeepSeek 的 `tokenizer.json` 在 transformers 5.x 下 `AutoTokenizer` 编码异常；改用手写 `tokenizers.Tokenizer.from_file`，BOS=100000 / EOS=100001。

## 数据 v2（32,983 行 / 9.64M 字符）

- 小综合 22,130 + persona_v2 1,540×4 + 翻译 2,400 + 人格多轮 320 + 老姚多轮 40 + 老姚单轮 44 + 工具/算术/表格 1,890（合成）。
- persona_v2：n336 1,507 行（56 行 `李晓→月小桃`；41 行 李晓=朋友保留）+ 33 行最小 lore；主线故事《陈深的故事》存档于 `docs/sft/lore_20270101/`。
- 构建：`ops/sft/_build_ds7b_v2_lore.py` → `..._persona.py` → `..._mix.py`；数据在 `docs/sft/`。

## 其它结果

- 610-v1 另两把尺：chat v2 **strict 433 / LLM 0-1 456**。
- 610-v3en：chat v2 **460 / 610**。
- WMT23（zh↔en 各 100 句，COMET-22）：chat v2 **0.8093**（en→zh 0.8323 / zh→en 0.7862）。

## 复现 / 目录

- 训练：`ops/sft/_ds7b_lora_sft_v2.py`；PEFT/合并：`_convert_ds7b_adapter_to_peft.py` → `_merge_ds7b_lora.py`。
- GGUF：`_export_ds7b_gguf.md`（llama.cpp f16 → Q4_K_M）；评测：`ops/eval/`；聊天页：`ops/chat/`。
- 完整记录：`docs/bench/ds7b-v2-20270101.md`（更早的 v1 记录：`docs/bench/ds7b-chenshen-20270101.md`）；V3.2 答卷：`docs/bench/api_anchors_20270101/`。

## 许可 / 说明

- 底座 DeepSeek-LLM-7B 遵循 [DeepSeek Model License](https://github.com/deepseek-ai/DeepSeek-LLM/blob/main/LICENSE-MODEL)（允许商用，需遵守条款）；派生权重同受约束。
- 训练数据为个人创作 + 合成语料；转载或再分发前请确认内容边界。610 为内部诊断卷，v1/v3en 不可混比。
