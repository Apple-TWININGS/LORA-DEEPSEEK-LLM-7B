# 陈深 chat-7B v2 → GGUF Q4_K_M 导出记录（2027-01-01）

目标：把 `adapters/chat_v2`（LoRA r=32 / α=64）合进 `deepseek-ai/deepseek-llm-7b-chat`，
产出 16GB 内存可跑的 GGUF **Q4_K_M**，并用 llama-server 自带 Web 聊天页。

## 环境

- 002：112 核 / 1TB 内存；torch 2.8.0+cu128、transformers 5.17.0。
- llama.cpp 源码：`llama-cpp-python 0.3.38` sdist 的 `vendor/llama.cpp`（LLAMA_VERSION 1.0，含 `convert_hf_to_gguf.py`、`tools/quantize`）；sdist 从阿里云 PyPI 镜像下载（002 连 GitHub 不通，files.pythonhosted.org 很慢）。
- 编译：`cmake -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DGGML_NATIVE=OFF`，然后 `cmake --build build --target llama-quantize -j 16`（另编了 `llama-tokenize` 做验证）。
- `pip install sentencepiece`（转换词表时用到）。

## 步骤

```bash
# 1) 合并 LoRA（CPU，约 14GB 内存）
python ops/sft/_merge_ds7b_lora.py \
  --model /root/autodl-tmp/models/ds7b_chat_ms_sd \
  --adapter /root/_ds7b_chat_lora_v2.pt \
  --out /root/autodl-tmp/models/ds7b_chat_v2_merged

# 2) 转 GGUF f16（这里用下面的 wrapper 处理 tokenizer 兼容）
python /root/_convert_ds7b_gguf.py
# 等价于：convert_hf_to_gguf.py <merged> --outfile ...-f16.gguf --outtype f16

# 3) 量化 Q4_K_M
cd <llama.cpp>/build/bin
LD_LIBRARY_PATH=. ./llama-quantize /root/autodl-tmp/models/chenshen-chat7b-v2-f16.gguf \
  /root/autodl-tmp/models/chenshen-chat7b-v2-Q4_K_M.gguf Q4_K_M
```

- 合并：210 个 LoRA 层（30 层 × q/k/v/o/gate/up/down），W += (alpha/r)·B@A；得到 13.8GB bf16 safetensors（3 shards），tokenizer / config / generation_config 一并拷贝。
- f16 GGUF：13,825,218,336 字节，273 个张量。
- Q4_K_M：**4,223,358,752 字节**（quant size 4023.91 MiB，4.88 BPW），量化耗时 83.6s。
  - sha256：`ef4ff78e3cacdd23e40a0a98ee6456b85003539cc595dcc233b2b84e65433f3c`

## transformers 5.x 的 tokenizer 兼容

- 这份 2023 版 DeepSeek tokenizer 的 `tokenizer.json` 与 HF 官方文件一致（BPE vocab 100000 + 15 个 added tokens；pre_tokenizer 里 digits 是 `individual_digits: true`）。
- llama.cpp 转换器用 `AutoTokenizer.encode(chktxt)` 的 hash 判断 pre-tokenizer；transformers 5.17 对这份老 tokenizer 的编码结果变了（hash 不再等于表里的 `049ecf…`），报：
  `NotImplementedError: BPE pre-tokenizer was not recognized - update get_vocab_base_pre()`。
- 解法：转换前把 `TextModel.get_vocab_base_pre` 兜底映射成 `deepseek-llm`（llama.cpp 有 `LLAMA_VOCAB_PRE_TYPE_DEEPSEEK_LLM` 实现）。wrapper：

```python
import sys
sys.path.insert(0, "<llama.cpp 源码目录>")
import conversion.base as cb
_orig = cb.TextModel.get_vocab_base_pre
def patched(self, tokenizer):
    try:
        return _orig(self, tokenizer)
    except NotImplementedError:
        print("WARN: tokenizer hash not recognized; forcing deepseek-llm", flush=True)
        return "deepseek-llm"
cb.TextModel.get_vocab_base_pre = patched
sys.argv = ["convert_hf_to_gguf.py", "<merged>", "--outfile", "<f16.gguf>", "--outtype", "f16"]
import convert_hf_to_gguf
convert_hf_to_gguf.main()
```

- 验证结果：
  - GGUF 元数据 `tokenizer.ggml.pre = deepseek-llm`、`general.architecture = llama`、`llama.context_length = 4096`；BOS=100000、EOS=100001。
  - `llama-tokenize -m ...gguf -p "你好，世界！12345 hello world"` 的 ids 与原始 `tokenizers.Tokenizer.from_file(tokenizer.json)` 完全一致：
    `[84313, 19304, 4997, 2160, 16, 17, 18, 19, 20, 39280, 1843]`。
  - `chat_template` 来自 `tokenizer_config.json`：开头 `{{ bos_token }}`，`User:` / `Assistant:`，生成提示以 `Assistant:` 结尾。
- 注意：GGUF 里 `tokenizer.ggml.add_bos_token = false`。聊天模板自己以 `{{ bos_token }}` 开头，所以 Web / `/v1/chat/completions` 会带 BOS；裸 completion 接口要自己加 BOS（100000）。

## 本机运行（i9-9880H / 16GB / 5500M 4GB）

```bat
llama-server.exe -m chenshen-chat7b-v2-Q4_K_M.gguf --alias chenshen-7b -t 8 -c 4096 ^
  -ctk q8_0 -ctv q8_0 -ngl 0 --host 127.0.0.1 --port 8080
```

Windows CPU 构建用 llama.cpp 官方 `b13880 / llama-b13880-bin-win-cpu-x64.zip`；浏览器开 `http://127.0.0.1:8080` 是自带 Web 聊天页。

本机实测（i9-9880H / 16GB / `-t 8` / `-c 4096` / q8_0 KV）：生成 ~7.5 tok/s、prompt 处理 ~25 tok/s；`你是谁？` 39 tokens / 5.0s；生成后 working set 约 4.9GB。Web UI 对浏览器（Accept-Encoding: gzip）返回 200；纯 `curl` 默认不带 gzip 会看到 415 “gzip is not supported by this browser”，加 `--compressed` 即可。

## 产物位置

- 002：`/root/autodl-tmp/models/chenshen-chat7b-v2-f16.gguf`、`/root/autodl-tmp/models/chenshen-chat7b-v2-Q4_K_M.gguf`、`/root/autodl-tmp/models/ds7b_chat_v2_merged/`。
- HF `WILL-GSL/ChenShen-7B`：`gguf/chenshen-chat7b-v2-Q4_K_M.gguf`、`adapters/chat_v2/`。
- 只发布 chat v2（Q4_K_M + PEFT adapter）；v1、base v2 是训练对照臂，不发 HF。
