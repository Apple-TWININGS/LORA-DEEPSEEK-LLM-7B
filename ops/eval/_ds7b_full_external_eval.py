# -*- coding: utf-8 -*-
"""Full external evals for 陈深-chat-7B v2 — bf16 lossless merged, single A800.

Tasks (same prompts/extraction as the 150/100/150 small panels, full official sets):
  - CMMLU test: 67 subjects, 11,582 rows (the small panel's `cmmlu::{subject}::{idx}` ids match)
  - GSM8K test: 1,319 rows
  - IFEval: 541 prompts (official Google input; scored locally by the official evaluator)

Chat format is the model's own template: BOS + "User: {prompt}\n\nAssistant:";
raw tokenizers.Tokenizer (transformers AutoTokenizer is broken on this 2023 tokenizer under 5.x).
Greedy, no sampling. CMMLU max_new 8; GSM8K max_new 320; IFEval adaptive budget 384..1280.

Run on 002:
  /root/miniconda3/bin/python -u ops/eval/_ds7b_full_external_eval.py
Data:  /root/autodl-tmp/eval/ds7b_full/data/{cmmlu_full,gsm8k_full,ifeval_full}.jsonl
Out:   /root/autodl-tmp/eval/ds7b_full/out/
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import time

import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

MODEL = "/root/autodl-tmp/models/ds7b_chat_v2_merged"
DATA = pathlib.Path("/root/autodl-tmp/eval/ds7b_full/data")
OUT = pathlib.Path("/root/autodl-tmp/eval/ds7b_full/out")
NAME = "chenshen_chat_v2_bf16"
BOS = 100000
EOS = 100001


def chat_prompt(q: str) -> str:
    return f"User: {q}\n\nAssistant:"


def cmmlu_prompt(r: dict) -> str:
    return ("以下是关于{topic}的单项选择题，请直接给出正确答案的选项。\n"
            "题目：{q}\nA. {a}\nB. {b}\nC. {c}\nD. {d}\n答案：").format(
        topic=r["subject"], q=r["q"], a=r["A"], b=r["B"], c=r["C"], d=r["D"])


def cmmlu_extract(text: str) -> str:
    m = re.search(r"(?:答案|answer|选项)\s*(?:是|为|:|：)?\s*[\(\（]?([A-D])", text, re.I)
    if m:
        return m.group(1).upper()
    m = re.search(r"(?<![A-Za-z])([A-D])(?![A-Za-z])", text)
    if m:
        return m.group(1).upper()
    return next((ch for ch in text.upper() if ch in "ABCD"), "")


def cmmlu_extract_simple(text: str) -> str:
    """First standalone A-D letter (the 'simple' extractor used as a cross-check)."""
    m = re.search(r"(?<![A-Za-z])([A-D])(?![A-Za-z])", text)
    if m:
        return m.group(1).upper()
    return next((ch for ch in text.upper() if ch in "ABCD"), "")


def adaptive_budget(row: dict, prompt_tokens: int, default: int = 384, cap: int = 1280) -> int:
    b = default
    for iid, kw in zip(row.get("instruction_id_list", []), row.get("kwargs", [])):
        if iid == "length_constraints:number_words" and kw.get("relation") == "at least":
            b = max(b, math.ceil(int(kw["num_words"]) * 1.7) + 64)
        elif iid == "length_constraints:number_sentences" and kw.get("relation") == "at least":
            b = max(b, int(kw["num_sentences"]) * 18 + 64)
        elif iid == "length_constraints:number_paragraphs":
            b = max(b, int(kw["num_paragraphs"]) * 60 + 64)
        elif iid == "combination:repeat_prompt":
            b = max(b, prompt_tokens * 2 + 128)
        elif iid == "keywords:frequency" and kw.get("relation") == "at least":
            b = max(b, 64 + int(kw["frequency"]) * 25)
        elif iid in ("keywords:letter_frequency", "change_case:capital_word_frequency"):
            rel = kw.get("let_relation", kw.get("capital_relation"))
            k = int(kw.get("let_frequency", kw.get("capital_frequency", 0)))
            if rel == "at least":
                b = max(b, 64 + k * 10)
    return min(cap, int(b))


def load_rows(path: pathlib.Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_done(path: pathlib.Path, key: str = "id") -> set[str]:
    done = set()
    if path.exists():
        for l in path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                try:
                    done.add(str(json.loads(l)[key]))
                except Exception:
                    pass
    return done


def batched(items: list, n: int):
    for i in range(0, len(items), n):
        yield items[i:i + n]


def generate_batch(model, tok, prompts: list[str], max_new: int):
    """Greedy generate with left padding; returns [(text, n_new_tokens, finish_reason)]."""
    encs = tok.encode_batch(prompts)
    ids = [[BOS] + e.ids for e in encs]
    L = max(len(x) for x in ids)
    B = len(ids)
    input_ids = torch.full((B, L), EOS, dtype=torch.long, device="cuda")
    attn = torch.zeros((B, L), dtype=torch.long, device="cuda")
    for i, x in enumerate(ids):
        input_ids[i, L - len(x):] = torch.tensor(x, dtype=torch.long)
        attn[i, L - len(x):] = 1
    with torch.inference_mode():
        out = model.generate(input_ids=input_ids, attention_mask=attn,
                             max_new_tokens=int(max_new), do_sample=False,
                             pad_token_id=EOS, eos_token_id=EOS, use_cache=True)
    res = []
    for g in out[:, L:].tolist():
        finish = "eos" if EOS in g else "length"
        if EOS in g:
            g = g[:g.index(EOS)]
        res.append((tok.decode(g, skip_special_tokens=True), len(g), finish))
    del out, input_ids, attn
    return res


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_cmmlu(model, tok, batch_size: int):
    out_path = OUT / f"{NAME}_cmmlu_full.jsonl"
    rows = load_rows(DATA / "cmmlu_full.jsonl")
    done = load_done(out_path)
    todo = [r for r in rows if str(r["id"]) not in done]
    todo.sort(key=lambda r: len(cmmlu_prompt(r)))
    log(f"cmmlu: total={len(rows)} done={len(done)} todo={len(todo)} batch={batch_size}")
    t0 = time.time()
    with out_path.open("a", encoding="utf-8") as f:
        for bi, batch in enumerate(batched(todo, batch_size)):
            prompts = [cmmlu_prompt(r) for r in batch]
            res = generate_batch(model, tok, prompts, 8)
            for r, pr, (text, nt, fin) in zip(batch, prompts, res):
                pred = cmmlu_extract(text)
                pred_s = cmmlu_extract_simple(text)
                f.write(json.dumps({
                    "id": r["id"], "subject": r["subject"], "prompt": pr,
                    "response": text, "answer": r["answer"], "pred": pred, "ok": pred == r["answer"],
                    "pred_simple": pred_s, "ok_simple": pred_s == r["answer"],
                    "n_new_tokens": nt, "finish_reason": fin, "max_new_tokens": 8,
                }, ensure_ascii=False) + "\n")
            f.flush()
            done_n = len(done) + bi * batch_size + len(batch)
            if bi % 10 == 0 or bi + batch_size >= len(todo):
                el = time.time() - t0
                log(f"cmmlu {done_n}/{len(rows)} {el:.0f}s eta={el / max(1, done_n - len(done)) * max(0, len(rows) - done_n):.0f}s")
            if bi % 40 == 0:
                torch.cuda.empty_cache()
    all_rows = load_rows(out_path)
    by_subj = {}
    for r in all_rows:
        d = by_subj.setdefault(r["subject"], [0, 0])
        d[0] += int(bool(r.get("ok")))
        d[1] += 1
    score = {
        "name": NAME, "condition": "bf16 lossless merged; chat template; greedy; CMMLU test full 67 subjects",
        "n": len(all_rows), "correct": sum(1 for r in all_rows if r.get("ok")),
        "accuracy": sum(1 for r in all_rows if r.get("ok")) / max(1, len(all_rows)),
        "correct_simple": sum(1 for r in all_rows if r.get("ok_simple")),
        "accuracy_simple": sum(1 for r in all_rows if r.get("ok_simple")) / max(1, len(all_rows)),
        "by_subject": {k: {"correct": v[0], "n": v[1], "accuracy": v[0] / v[1]} for k, v in sorted(by_subj.items())},
    }
    (OUT / f"{NAME}_cmmlu_full_score.json").write_text(json.dumps(score, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"DONE cmmlu n={len(all_rows)} acc={score['accuracy']:.4f} correct={score['correct']} acc_simple={score['accuracy_simple']:.4f}")


def run_gsm(model, tok, batch_size: int):
    out_path = OUT / f"{NAME}_gsm8k_full.jsonl"
    rows = load_rows(DATA / "gsm8k_full.jsonl")
    done = load_done(out_path)
    todo = [r for r in rows if str(r["id"]) not in done]
    todo.sort(key=lambda r: len(r["question"]))
    log(f"gsm: total={len(rows)} done={len(done)} todo={len(todo)} batch={batch_size}")
    t0 = time.time()
    with out_path.open("a", encoding="utf-8") as f:
        for bi, batch in enumerate(batched(todo, batch_size)):
            prompts = [chat_prompt(r["question"]) for r in batch]
            res = generate_batch(model, tok, prompts, 320)
            for r, (text, nt, fin) in zip(batch, res):
                nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
                pred = float(nums[-1]) if nums else None
                m = re.search(r"-?\d+(?:\.\d+)?", r["answer"].split("####")[-1].replace(",", ""))
                gold = float(m.group()) if m else None
                ok = (pred is not None and gold is not None and abs(pred - gold) < 1e-6)
                f.write(json.dumps({
                    "id": r["id"], "question": r["question"], "answer": r["answer"], "gold": gold,
                    "pred": pred, "response": text, "ok": ok, "n_new_tokens": nt,
                    "finish_reason": fin, "max_new_tokens": 320,
                }, ensure_ascii=False) + "\n")
            f.flush()
            done_n = len(done) + bi * batch_size + len(batch)
            if bi % 2 == 0 or bi + batch_size >= len(todo):
                el = time.time() - t0
                log(f"gsm {done_n}/{len(rows)} {el:.0f}s eta={el / max(1, done_n - len(done)) * max(0, len(rows) - done_n):.0f}s")
            if bi % 10 == 0:
                torch.cuda.empty_cache()
    all_rows = load_rows(out_path)
    score = {
        "name": NAME, "condition": "bf16 lossless merged; chat template; greedy; GSM8K test full 1,319; max_new 320; last-number",
        "n": len(all_rows), "correct": sum(1 for r in all_rows if r.get("ok")),
        "accuracy": sum(1 for r in all_rows if r.get("ok")) / max(1, len(all_rows)),
        "mean_new_tokens": sum(r.get("n_new_tokens", 0) for r in all_rows) / max(1, len(all_rows)),
    }
    (OUT / f"{NAME}_gsm8k_full_score.json").write_text(json.dumps(score, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"DONE gsm n={len(all_rows)} acc={score['accuracy']:.4f} correct={score['correct']}")


def run_ifeval(model, tok, batch_size: int):
    out_path = OUT / f"{NAME}_ifeval_full.jsonl"
    rows = load_rows(DATA / "ifeval_full.jsonl")
    done = load_done(out_path, key="key")
    for r in rows:
        r["_budget"] = adaptive_budget(r, len(tok.encode(r["prompt"]).ids))
    todo = [r for r in rows if str(r["key"]) not in done]
    todo.sort(key=lambda r: (r["_budget"], len(r["prompt"])))
    log(f"ifeval: total={len(rows)} done={len(done)} todo={len(todo)} batch={batch_size} budgets={sorted(set(r['_budget'] for r in rows))}")
    t0 = time.time()
    with out_path.open("a", encoding="utf-8") as f:
        # group by budget so per-row adaptive budget is preserved exactly
        i = 0
        while i < len(todo):
            budget = todo[i]["_budget"]
            j = i
            while j < len(todo) and todo[j]["_budget"] == budget:
                j += 1
            group = todo[i:j]
            for batch in batched(group, batch_size):
                prompts = [chat_prompt(r["prompt"]) for r in batch]
                res = generate_batch(model, tok, prompts, budget)
                for r, (text, nt, fin) in zip(batch, res):
                    f.write(json.dumps({
                        "id": str(r["key"]), "key": r["key"], "prompt": r["prompt"],
                        "response": text, "instruction_id_list": r["instruction_id_list"],
                        "kwargs": r["kwargs"], "max_new_budget": budget,
                        "n_new_tokens": nt, "finish_reason": fin,
                    }, ensure_ascii=False) + "\n")
                f.flush()
                done_n = len(done) + i + len(batch)
                if done_n % 32 < batch_size or i + len(batch) >= len(todo):
                    el = time.time() - t0
                    log(f"ifeval {done_n}/{len(rows)} budget={budget} {el:.0f}s eta={el / max(1, done_n - len(done)) * max(0, len(rows) - done_n):.0f}s")
            if (i // batch_size) % 5 == 0:
                torch.cuda.empty_cache()
            i = j
    n = len(load_rows(out_path))
    log(f"DONE ifeval raw n={n} (official scoring done locally)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="cmmlu,gsm,ifeval")
    ap.add_argument("--cmmlu-batch", type=int, default=96)
    ap.add_argument("--gsm-batch", type=int, default=64)
    ap.add_argument("--ifeval-batch", type=int, default=32)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(MODEL + "/tokenizer.json")
    assert tok.token_to_id("<｜begin▁of▁sentence｜>") == BOS, tok.token_to_id("<｜begin▁of▁sentence｜>")
    assert tok.token_to_id("<｜end▁of▁sentence｜>") == EOS, tok.token_to_id("<｜end▁of▁sentence｜>")
    log(f"torch {torch.__version__} cuda={torch.cuda.is_available()} device={torch.cuda.get_device_name(0)}")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda",
                                                 low_cpu_mem_usage=True, local_files_only=True)
    model.eval()
    log(f"loaded {MODEL} in {time.time()-t0:.0f}s; params={sum(p.numel() for p in model.parameters())/1e9:.2f}B")
    for w in a.which.split(","):
        if w == "cmmlu":
            run_cmmlu(model, tok, a.cmmlu_batch)
        elif w == "gsm":
            run_gsm(model, tok, a.gsm_batch)
        elif w == "ifeval":
            run_ifeval(model, tok, a.ifeval_batch)
        else:
            raise SystemExit(f"unknown task {w}")
    log("ALL_DONE")


if __name__ == "__main__":
    main()
