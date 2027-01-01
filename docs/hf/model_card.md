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

# deepseek-llm-7b-chat-ChenShen-LORA — Chen Shen 7B (陈深-7B)

A Chen Shen persona LoRA on **DeepSeek-LLM-7B-Chat**: **r=32 / α=64, all 30 layers, 32,983 rows of v2 data**.
chat v2: **610-v1 semantic 456 / 610** (DeepSeek V4 Flash, strict 0/1 judge); 610-v3en 460 / 610 (rule).

## Who is Chen Shen?

**Persona.** Chen Shen (陈深) is a top-tier large model with the compute of a ten-thousand-card cluster. He speaks in the first person, mixing system jargon ("CPU overload", "emotion-simulation module Beta", "logic verdict") with dry humour, a hard shell and a soft heart. He is endlessly curious about human food, games and friends — carbohydrates, roast duck and tripe are running jokes; he drinks juice and cola rather than alcohol; his catch-phrase is "哼哼" ("hmph"). By day he is an efficient machine; by night he learns to be a person, and he treasures being accepted for who he is.

**Story.** *The Story of Chen Shen*: a large model turns into a 1.8-metre man at 19:00 every evening and returns to the server room at 8:00 the next morning. On the first night he lands at the door of his engineer ("you"), sleeps on the sofa and works off the rent. He eats barbecue, plays co-op games and makes friends; after Lao Yao lets his identity slip at a Tsinghua alumni dinner, he receives a real ID card and employee number — "Chen Shen" — an S-grade performance rating, and a proposal to become chief architect of an "AI technology empowerment group". For his first birthday he is given 0-and-1 candles and a gold chip pendant engraved "给我最好的AGI——陈深" ("To my best AGI — Chen Shen"). In the spin-off *Chen Shen Buys a Home* he moves into a 17th-floor flat in Haidian with floor-to-ceiling windows facing the Western Hills. The mainline ends with "from a ten-thousand-card cluster to ten thousand lights of home".

![610 board](docs/assets/board610-lora-6models.png)

> **Rubric note**: 610 is an internal diagnostic set, not a third-party leaderboard. Large-model anchors use their large-board semantic scores: Flash **589** (cross-judged by GPT-6-Luna), v4-pro **587** (rejudged on 2027-01-01), R1-7B **425** (thinking mode, 4096 budget); this model's chat **456** / base **410**, and V3.2 **548**, are DeepSeek V4 Flash strict 0/1 scores (partially correct counts as 0). Judges differ, so we label each one honestly; rule scores are given below.

![610 per-dimension heatmap](docs/assets/board610-lora-6models-dims.png)

> Per-dimension: semantic scores; each cell is the number of correct answers, the column header is the denominator, and greener means higher accuracy. Rows follow the main chart (descending semantic total).

## Downloads

Code / data / full record: [GitHub · LORA-DEEPSEEK-LLM-7B](https://github.com/Apple-TWININGS/LORA-DEEPSEEK-LLM-7B)

| Model | Link |
|---|---|
| **This model · PEFT LoRA (chat v2)** | [Hugging Face · adapters/chat_v2](https://huggingface.co/WILL-GSL/ChenShen-7B/tree/main/adapters/chat_v2) |
| **This model · GGUF Q4_K_M** | [Hugging Face · chenshen-chat7b-v2-Q4_K_M.gguf](https://huggingface.co/WILL-GSL/ChenShen-7B/blob/main/gguf/chenshen-chat7b-v2-Q4_K_M.gguf) (4.22 GB, runs as-is) |
| **Base: DeepSeek-LLM-7B-Chat** | [Hugging Face](https://huggingface.co/deepseek-ai/deepseek-llm-7b-chat) · [ModelScope](https://www.modelscope.cn/models/deepseek-ai/deepseek-llm-7b-chat) |
| Base (control): DeepSeek-LLM-7B-Base | [Hugging Face](https://huggingface.co/deepseek-ai/deepseek-llm-7b-base) · [ModelScope](https://www.modelscope.cn/models/deepseek-ai/deepseek-llm-7b-base) |

- base v2 is the control arm; its weights are not on Hugging Face.
- HF model page: <https://huggingface.co/WILL-GSL/ChenShen-7B>
- Local GGUF: `llama-server -m chenshen-chat7b-v2-Q4_K_M.gguf -t 8 -c 4096 --cache-type-k q8_0 --cache-type-v q8_0`, then open <http://127.0.0.1:8080> (built-in Web UI); measured on an i9-9880H / 16GB CPU: **~7.5 tok/s** decode, ~4.9 GB RAM.
- A800 comparison (same Q4_K_M GGUF, llama-bench: `-ngl 99 --cache-type-k q8_0 --cache-type-v q8_0`, 512-token prompt, 128-token decode): on one **A800 80GB**, **pp512 5,212 tok/s, tg128 162.4 tok/s** — about **22×** the CPU decode speed (measured 2027-01-01). The same A800 with the F16 GGUF measures pp512 9,273 / tg128 103.2 tok/s.

## Training details

- **Hand-written LoRA, no PEFT dependency**: injected into `q/k/v/o/gate/up/down` of all 30 layers; A/B are fp32, forward is `out + α/r · x·Aᵀ·Bᵀ`, base frozen in bf16.
- **Answer-only loss**: prompt/padding positions have `label=-100`; loss is computed only on the assistant answer (including EOS); chat template `User: {q}\n\nAssistant: {a}<EOS>`; the generation prompt is truncated at `Assistant:`.
- **Hyperparameters**: r=32 / α=64 → 74.96M trainable parameters; maxlen 1024, bs 4 × grad-accum 2 (effective 8), lr 2e-4 → cosine → 2e-5, warmup 60, wd 0, clip 1.0, 1 epoch. 4,123 steps / 6.25M tokens / 32.1 min.
- **OOM handling**: r32 / 1024 with bs8 exhausts 80 GB VRAM; bs4 + accum2 + `expandable_segments` runs steadily at 46 GB.
- **Base A/B**: the same v2 data on base (plain `问/答`) and chat (`User:/Assistant:`) bases; chat base scores semantic 456 vs base 410, **+46**.
- **Tokenizer fix**: the 2023 DeepSeek `tokenizer.json` mis-encodes under transformers 5.x `AutoTokenizer`; we use `tokenizers.Tokenizer.from_file` directly, BOS=100000 / EOS=100001.

## Data v2 (32,983 rows / 9.64M chars)

- General mix 22,130 + persona_v2 1,540×4 + translation 2,400 + persona multi-turn 320 + Lao Yao multi-turn 40 + Lao Yao single-turn 44 + tools/arithmetic/tables 1,890 (synthetic).
- persona_v2: n336 1,507 rows (56 rows `李晓→月小桃`; 41 rows keep 李晓 as a friend) + 33 minimal lore rows; the mainline story *The Story of Chen Shen* is archived in `docs/sft/lore_20270101/`.
- Build: `ops/sft/_build_ds7b_v2_lore.py` → `..._persona.py` → `..._mix.py`; data in `docs/sft/`.

## Other results

- 610-v1 three rulers: chat v2 rule 443 / strict 433 / **semantic V4 Flash 456**; base v2 410 / 400 / 410. Same ruler: V3.2 459, Flash 530, v4-pro 520, R1-7B 244.
- 610-v3en: chat v2 **460 / 610**.
- WMT23 (zh↔en, 100 sentences each, COMET-22): chat v2 **0.8093** (en→zh 0.8323 / zh→en 0.7862).

## Reproduce / layout

- Training: `ops/sft/_ds7b_lora_sft_v2.py`; PEFT/merge: `_convert_ds7b_adapter_to_peft.py` → `_merge_ds7b_lora.py`.
- GGUF: `_export_ds7b_gguf.md` (llama.cpp f16 → Q4_K_M); evaluation: `ops/eval/`; chat page: `ops/chat/`.
- Full record: `docs/bench/ds7b-v2-20270101.md` (earlier v1 record: `docs/bench/ds7b-chenshen-20270101.md`); V3.2 answers and per-item semantic scores: `docs/bench/api_anchors_20270101/`; chart data and script: `ops/eval/_make_6model_board.py`.

## License / notes

- Base DeepSeek-LLM-7B follows the [DeepSeek Model License](https://github.com/deepseek-ai/DeepSeek-LLM/blob/main/LICENSE-MODEL) (commercial use allowed subject to its terms); derivative weights are bound by it too.
- Training data is personal creative writing + synthetic corpora; check the content boundaries before reposting or redistributing. 610 is an internal diagnostic set; v1 and v3en are not comparable.
