# 陈深-chat-7B v2 外部小卷（2027-01-01）

> **2027-01-02 更新**：已在 **bf16 无损合并版** 上重跑官方**全量**：CMMLU 5,724/11,582 = 49.42%、GSM8K 658/1,319 = 49.89%、IFEval strict 187/541 = 34.57% / loose 199/541 = 36.78%。见 [ds7b-v2-external-full-20270102.md](ds7b-v2-external-full-20270102.md)。本页保留 Q4_K_M 小卷记录。

> 对象：**陈深-chat-7B v2**（DeepSeek-LLM-7B-Chat + v2 数据 LoRA，merged）。三卷：**CMMLU-150 / GSM8K-100 / IFEval-150**，均为官方固定小样本子集（与 1.5B 线同一份数据，`docs/bench/external_small/`）。
> 运行：002 A800 80GB；**Q4_K_M GGUF**（已发布的 `chenshen-chat7b-v2-Q4_K_M.gguf`）+ llama.cpp `llama-server`（vendor 0.3.38，build f5e6915），`-ngl 99 -c 4096 -t 8 --cache-type-k q8_0 --cache-type-v q8_0`；chat 模板 `User: {q}\n\nAssistant:`，`temperature=0`、单样本 greedy。
> 说明：这三卷是在 **Q4_K_M（发布用的 GGUF）** 上跑的，不是 bf16 merged；并且与 1.5B 的 V42b 训练共享同一块 GPU（当时 decode ≈ 29 tok/s）。卡上的 610 / WMT23 数字是 bf16 merged，两批口径不同，不要混比。

## 结果

| 卷 | 结果 | 明细 |
|---|---:|---|
| **CMMLU-150**（0-shot A–D） | **68 / 150 = 45.3%** | 官方 CMMLU v1.0.1 67 科固定 150 题；prompt 与 1.5B 面板相同（“以下是关于…的单项选择题…”），用 chat 模板包成 User/Assistant；max_new 8；取回答里第一个 A–D 字母（与项目 `cmmlu_extract` 一致；150 题上“robust 抽取”和“首个 A–D 字母”结果完全相同） |
| **GSM8K-100** | **46 / 100 = 46.0%** | 官方 test 前 100；question 作 chat user 消息；max_new 320；预测取回答最后一个数字，gold 取 `####` 后数字；无 CoT/few-shot/工具；空预测 0；回答平均 252 字符 |
| **IFEval-150** | **strict 50 / 150 = 33.3%**；**loose 52 / 150 = 34.7%** | 官方 IFEval 541 的固定 150 题；原 prompt 作 chat user 消息；自适应预算 384–1280（与 1.5B 面板同一公式）；Google 官方 evaluator |

原始与逐题文件：`docs/bench/ds7b-chenshen-20270101/v2/external/`（`chenshen_chat_v2_{cmmlu,gsm8k100,ifeval}.jsonl`、`*_scored.jsonl`、`*_score.json`、`summary.json`）。运行脚本：`ops/eval/_ds7b_external_eval.py`（在 002 上通过 `http://127.0.0.1:8099` 调 llama-server）。

## 怎么读

- **CMMLU-150 45.3%** 是 0-shot 中文知识选择题，随机基线 25%；与 1.5B 的 CMMLU-150 不同卷不可直接比较（1.5B 用的是无 chat 模板的原始 prompt，且模型规模差 5 倍多）。150 题上 ±几题就会动 2–3 个百分点，只作绝对水平参考。
- **GSM8K-100 46/100**：比 1.5B SFT-10.2 的 11/100、SFT-Soup 的 22/100 高，但 7B chat 与 1.5B 的 prompt/预算/模板均不同（7B 是 chat 模板、max_new 320；1.5B 面板为 `问/答`、max_new 200），只能当“这个 7B 会做题”的方向性读数。
- **IFEval-150 strict 33.3% / loose 34.7%**：英文指令跟随，150 题；这个分数偏低（7B chat 底座本身不是指令跟随专家，v2 数据里 IF 占比也小），是当前短板之一。
- 三卷都是 **Q4_K_M**；如果以后要在 bf16 merged 上复测，等 002 训练空档可直接用同脚本 + transformers 加载 `merged_chat_v2`。

## 与已有 ChenShen 7B 结果的关系

| 卷 | ChenShen chat v2 | 备注 |
|---|---:|---|
| 610-v1 语义（DeepSeek V4 Flash 严判） | 456 / 610 | bf16 merged（2027-01-01） |
| 610-v3en（规则） | 460 / 610 | bf16 merged |
| WMT23 zh↔en（COMET-22） | 0.8093 | bf16 merged |
| CMMLU-150 | 45.3% | **Q4_K_M**，本次 |
| GSM8K-100 | 46/100 | **Q4_K_M**，本次 |
| IFEval-150 strict / loose | 33.3% / 34.7% | **Q4_K_M**，本次 |

HardBench v1（90 题）chat v2 仍未跑；v1 base-7B 是 37/90。
