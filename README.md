# LORA-DEEPSEEK-LLM-7B —— 陈深-7B

> 在 **DeepSeek-LLM-7B-base / chat** 上做的 LoRA 实验：陈深人格 + 老姚记忆 + 小综合数据。
> 从零训练的主仓库（全参 1.5B / 500M 模型）是 [Training-a-transformer-from-scratch](https://github.com/Apple-TWININGS/Training-1.514B-transformer-from-scratch)；
> **LoRA（外部预训练底座）相关的代码 / 数据 / 评测 / 文档独立放在本仓库**，不混进「从零训练」那条线。

## 结果速览（610 内部诊断卷，同 bench / 同判分；非第三方榜单）

| 臂 | 底座 | 数据 / 配方 | 610-v1 L0 | v1 strict | v1 LLM 0/1 | 610-v3en L0 |
|---|---|---|---:|---:|---:|---:|
| v1 | DeepSeek-LLM-7B-base | v1 数据（28,222 行），r=16，maxlen 768，plain `问/答` | 408 | 398 | 415 | 426 |
| base v2 | DeepSeek-LLM-7B-base | v2 数据（32,983 行），r=32，maxlen 1024，plain | 410 | 400 | 410 | — |
| **chat v2** | **DeepSeek-LLM-7B-Chat** | v2 数据（同上），r=32，maxlen 1024，`User:/Assistant:` 模板 | **443** | **433** | **456** | **460** |

- **同数据下换 chat 底座 = +33 L0 / +33 strict / +46 LLM**；v2 数据套在 base 上 ≈ 持平（408→410）。
- 分维亮点（v1 → chat v2，610-v1 L0）：reasoning 16→31、knowledge 66→70、code 15→19、fmt 8→11、translation 18→21、safety 46→49（49/49）、domain 92→96；agent 85→81、creative 23→19。
- 610 榜 API 锚点（同 judge_v5 口径）：Qwen2.5-1.5B-Instruct 396、Qwen3-1.7B 404、Kimi-K3 532、DeepSeek-v4-pro 520。
- **WMT23（200 句留出，COMET-22）**：v1 base-7B 0.5794 → **chat v2 0.8093**（en→zh 0.8323 / zh→en 0.7862）；1.5B V33-DPO 0.7342。HardBench v1：v1 base-7B 37/90（chat v2 待跑）。
- 口径提醒：v1/base v2 用 plain 格式、chat v2 用 chat 模板；v1 与 v2 的 rank/length/数据量不同 → 「chat v2 vs v1」是整套对比，「base v2 vs chat v2」才是同数据底座对比。

## 目录

| 路径 | 内容 |
|---|---|
| `docs/bench/ds7b-chenshen-20270101.md` | v1（base-7B）实验记录：数据、LoRA、对照探针、610-v1/v3en、WMT23、HardBench、聊天页 |
| `docs/bench/ds7b-v2-20270101.md` | v2（数据 v2 + base/chat A/B）实验记录 |
| `docs/bench/ds7b-chenshen-20270101/` | v1 产物：610 答卷/LLM/探针、`v2/` 下 base v2 & chat v2 产物 |
| `docs/sft/lore_20270101/` | 三篇陈深 lore 原文（txt）+ 最小 lore 数据说明 |
| `docs/sft/ds7b_v2_lore_chenshen_20270101.jsonl` | 33 行最小 lore（26 QA + 7 硬设定） |
| `docs/sft/ds7b_v2_persona_20270101.jsonl` | 1,540 行人设（n336 改名 + lore） |
| `docs/sft/ds7b_v2_translation_2400.jsonl` | v2 翻译样本（2,400） |
| `docs/sft/n336_s16.json` | 人设数据源（与主仓库同份） |
| `ops/sft/` | 数据构建 & LoRA 训练脚本（v1 / v2：`_ds7b_lora_sft.py`、`_ds7b_lora_sft_v2.py`、`_build_ds7b_*.py`） |
| `ops/eval/` | 7B 评测：`_ds7b_model.py`（加载 base+LoRA）、`_eval_ds7b_*`、`_ds7b_ask.py`、probe |
| `ops/chat/_ds7b_chat_server.py`、`_ds7b_tunnel.py` | 陈深-7B 聊天页（远端常驻模型 + 本机 SSH 隧道） |

## 数据 v2（32,983 行 / 9.64M 字符）

v1 general 22,130（原样）+ 老姚 44 + persona_v2 1,540×4 + 老姚多轮 40 + 翻译 2,400 + persona 多轮 320 + 工具/算术/表格 1,890（合成）。

- persona_v2：`n336_s16` 1,512 行里 **56 行恋爱线 `李晓→月小桃`**、41 行 `李晓=朋友` 保留、**剔除 5 行非陈深线内容**；+ 33 行最小 lore（《从代码到人间》26 条 QA + 7 条硬设定：爱人=月小桃、室友/兄弟=夜神月、第一监护人=老姚、爸爸=老板、一家三口、称呼等）。
- 三篇 lore 只入《从代码到人间》一条时间线；《牛马》《拉尼亚凯亚》原文存档但不入训（怕 7B 混淆时间线）。
- 构建：`python ops/sft/_build_ds7b_v2_lore.py` → `..._persona.py` → `..._mix.py`（见各脚本头部的输入路径）。
- **数据卫生**：发布版把 1 条训练期设定问答改写成了中性的「陈深和夜神月是怎么认识的？」；其余与训练数据一致。

## 训练

```bash
# v1（base-7B, plain, r16/768）
python ops/sft/_ds7b_lora_sft.py
# v2（r32/1024, bs4×accum2；base=plain / chat=User:Assistant 模板）
python ops/sft/_ds7b_lora_sft_v2.py --model <MODEL_DIR> --mode chat|plain \
    --data /root/_ds7b_sft_mix_v2.jsonl --out /root/_ds7b_chat_lora_v2.pt --bs 4 --accum 2
```

- 手写 LoRA（不依赖 peft）：`q/k/v/o/gate/up/down` 全 30 层，答案位训练（prompt 位 label=-100）。
- 模型（ModelScope）：`deepseek-ai/deepseek-llm-7b-base`、`deepseek-ai/deepseek-llm-7b-chat`；tokenizer 用 `tokenizers.Tokenizer.from_file(tokenizer.json)`（transformers AutoTokenizer 在这版有坑）。
- Adapter（~300MB，未入库）：15553 `/root/_ds7b_lora.pt`（v1）、`/root/_ds7b_chat_lora_v2.pt`、`/root/_ds7b_base_lora_v2.pt`。

## 评测

脚本在 `ops/eval/`：610-v1（`_eval_ds7b_610.py` / `_eval_ds7b_chat_v2.py` / `_eval_ds7b_base_v2.py`）、v3en / WMT23（`_ds7b_eval_extra.py` / `_eval_ds7b_chat_v2_extra.py`）、HardBench（`_ds7b_eval_extra.py` 的 hardbench 分支）、LLM 0/1（主仓库 `ops/eval/_judge610_v1_llm.py`）、strict（主仓库 `dist/judge_v5_strict`）。
评测在服务器 `/root/repo` 下运行（脚本里的 `REPO=/root/repo` 指向主仓库部署副本，只读用其题库/judge）；本仓库主要保存 7B 相关脚本与结果。

## 聊天页

`ops/chat/_ds7b_chat_server.py`（只绑 127.0.0.1:7861，常驻 GPU，单生成锁）+ `ops/chat/_ds7b_tunnel.py`（本机 SSH 隧道）。
多轮：history 展平成 `问：…答：…`，总窗口 ≤4000 token；默认回复上限 1200、最高 2000；温度 0 / 0.7 / 1.0；上下文裁剪 ≤12 轮。

## 说明 / 限制

- 610 是内部诊断卷（v1/v3en 口径不可混比），不是第三方 benchmark；点估计、小样本。
- 训练/评测路径里保留了服务器配置（`REPO=/root/repo`、`/root/autodl-tmp/...`），换机器需改路径常量。
- 数据/故事为个人创作语料；转载或再分发前请自行确认内容边界。
