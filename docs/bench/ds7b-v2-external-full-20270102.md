# 陈深-chat-7B v2 外部全量测试（bf16 无损合并版，2027-01-02）

> 对象：**陈深-chat-7B v2 bf16 无损合并版**（DeepSeek-LLM-7B-Chat + v2 LoRA，`merged_chat_v2`，HF `WILL-GSL/ChenShen-7B` / ModelScope 根目录；3 个 safetensors 分片 13.8 GB）。  
> 运行：002 A800 80GB，独占；`transformers 5.17.0` + `torch 2.8.0+cu128`，`AutoModelForCausalLM`（bf16），greedy（`do_sample=False`），chat 模板 `BOS + "User: {prompt}\n\nAssistant:"`（BOS=100000, EOS=100001；raw `tokenizers.Tokenizer`）。  
> 三卷均为**官方全量**：CMMLU test 67 科 11,582 题；GSM8K test 1,319 题；IFEval 541 条。prompt/抽取与 2027-01-01 的 150/100/150 小卷完全一致，且已验证小卷是全量数据的子集。

## 结果

| 卷 | 全量结果（bf16 merged） | 之前小卷（Q4_K_M，2027-01-01） |
|---|---:|---:|
| **CMMLU test**（67 科，0-shot A–D，max_new 8） | **5,724 / 11,582 = 49.42%** | 68 / 150 = 45.33% |
| **GSM8K test**（0-shot，max_new 320，取最后数字） | **658 / 1,319 = 49.89%** | 46 / 100 = 46.0% |
| **IFEval**（541，自适应预算 384–1280） | **strict 187 / 541 = 34.57%**；**loose 199 / 541 = 36.78%** | strict 50 / 150 = 33.33%；loose 52 / 150 = 34.67% |

- CMMLU 主口径为**回答中第一个独立 A–D 字母**（与之前小卷报告的“首个 A–D 字母”一致）。脚本里另一套 robust 正则（优先匹配“答案/选项 + 字母”）在这 11,582 题上为 **5,723（49.41%）**，只差 1 题：`cmmlu::jurisprudence::231`，回答 `C。解析：选项A表述错误`，robust 正则误抓了“选项A”，首字母口径取 `C`（正确）。两套都保留在逐题 JSONL 中（`pred`/`ok` 与 `pred_simple`/`ok_simple`）。
- GSM8K：预测取回答中最后一个数字，gold 取 `####` 后数字；1,302 题命中 EOS，17 题到 320 token 上限；平均生成 102.5 个新 token（中位数 94）。
- IFEval（Google 官方 evaluator，本地按官方 `input_data.jsonl` 对 541 条评分）：strict 187/541（指令级 388/834 = 46.52%），loose 199/541（指令级 403/834 = 48.32%）；467/541 命中 EOS，平均 169.2 个新 token，预算分布 384（491 题）到 1280（7 题）。
- CMMLU 分科（仅作诊断）：最低为 `high_school_mathematics` 34/164（20.7%）、`college_actuarial_science` 23/106（21.7%）；最高为 `legal_and_moral_basis` 177/214（82.7%）、`arts` 128/160（80.0%）。完整分科在 `*_cmmlu_full_score.json`。

## 口径与限制

- 这是**官方全量 test**，不是小样本；但仍是 zero-shot、无 few-shot/CoT/工具、no self-consistency，不能当官方榜单成绩。GSM8K 主要受 320-token 上限与无 CoT few-shot 限制；CMMLU 的 topic 用官方英文科目名（与小卷一致）；IFEval 的 prefill 预算公式与小卷一致。
- 与之前 Q4_K_M 小卷的差异同时混合了**权重精度**（bf16 无损合并 vs 4-bit）和**题集**（全量 vs 固定小样本）两个因素，不能把差异全归因于量化。
- 全量评测使用 batch（CMMLU 96 / GSM8K 64 / IFEval 按预算分组 batch 32，左 padding），greedy；与小卷的逐条 greedy 在数值上可能有极小的 batch 舍入差异，本轮结果均以本批生成原文为准。
- 模型是 chat v2；这次用的是已发布的 **bf16 无损合并权重**，不是 Q4 发布 GGUF，也不是底座裸模型。
- 本轮运行时间：加载 3 s；CMMLU 143 s；GSM8K 233 s；IFEval 331 s（合计约 12 分钟，A800 80GB 独占）。

## 复现

- 评测脚本：`ops/eval/_ds7b_full_external_eval.py`（bf16 merged，3 卷；可 `--which cmmlu,gsm,ifeval`，支持断点续跑）。在 002 上：`/root/miniconda3/bin/python -u ops/eval/_ds7b_full_external_eval.py`。
- IFEval 官方评分：`ops/eval/_ds7b_full_ifeval_score.py`（本地 CPU；需 Google `instruction_following_eval` evaluator、官方 `input_data.jsonl` 与 nltk_data；脚本会自读 UTF-8，规避 Windows 默认编码问题）。
- 权重：`/root/autodl-tmp/models/ds7b_chat_v2_merged`（与本仓 HF `merged_chat_v2/` 同一份权重；5 个抽样张量 SHA-256 与训练机一致）。
- 数据（全量，已入仓）：`docs/bench/external_full/`（`cmmlu_full.jsonl` 11,582、`gsm8k_full.jsonl` 1,319、`ifeval_full.jsonl` 541、`manifest.json` 含源文件与构建文件 SHA-256）。
- 逐题输出与评分：`docs/bench/ds7b-chenshen-20270101/v2/external_full/`：
  - `chenshen_chat_v2_bf16_cmmlu_full.jsonl` / `chenshen_chat_v2_bf16_cmmlu_full_score.json`
  - `chenshen_chat_v2_bf16_gsm8k_full.jsonl` / `chenshen_chat_v2_bf16_gsm8k_full_score.json`
  - `chenshen_chat_v2_bf16_ifeval_full.jsonl`
  - `ifeval/ifeval_summary.json`、`ifeval/official_strict.jsonl`、`ifeval/official_loose.jsonl`、`ifeval/ifeval_responses.jsonl`
  - `summary.json`（本报告的机器可读汇总）。
- 之前 Q4_K_M 小卷：`docs/bench/ds7b-v2-external-20270101.md`（脚本 `ops/eval/_ds7b_external_eval.py`）。

## 与已有结果的关系

| 卷 | ChenShen chat v2（bf16 merged） | 备注 |
|---|---:|---|
| 610-v1 三口径 | rule 443 / strict 433 / semantic V4 Flash 456 | bf16 merged（内部榜） |
| 610-v3en（规则） | 460 / 610 | bf16 merged（内部榜） |
| WMT23 zh↔en（COMET-22） | 0.8093 | bf16 merged |
| CMMLU-150（Q4_K_M） | 45.3% | 小卷；本轮全量 49.42%（bf16） |
| GSM8K-100（Q4_K_M） | 46.0% | 小卷；本轮全量 49.89%（bf16） |
| IFEval-150（Q4_K_M） | strict 33.3% / loose 34.7% | 小卷；本轮全量 strict 34.57% / loose 36.78%（bf16） |
