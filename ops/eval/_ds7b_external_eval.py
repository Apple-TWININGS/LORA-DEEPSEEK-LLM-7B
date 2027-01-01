# -*- coding: utf-8 -*-
"""External small panels for ChenShen chat v2 via a running llama-server (OpenAI chat endpoint).

Runs on 002. Data: /root/repo/docs/bench/external_small/{cmmlu_150,ifeval_150,gsm8k_100}.jsonl
Output: /root/autodl-tmp/eval/ds7b_ext/chenshen_chat_v2_*.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import sys
import time
import urllib.request

from tokenizers import Tokenizer

URL = "http://127.0.0.1:8099/v1/chat/completions"
DATA = pathlib.Path("/root/repo/docs/bench/external_small")
OUT = pathlib.Path("/root/autodl-tmp/eval/ds7b_ext")
NAME = "chenshen_chat_v2"
TOK = Tokenizer.from_file("/root/autodl-tmp/models/ds7b_chat_v2_merged/tokenizer.json")


def ask(prompt: str, max_tokens: int) -> tuple[str, dict]:
    body = json.dumps({"messages": [{"role": "user", "content": prompt}],
                       "max_tokens": int(max_tokens), "temperature": 0}).encode("utf-8")
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    d = json.loads(urllib.request.urlopen(req, timeout=1200).read().decode("utf-8", "replace"))
    msg = (d.get("choices") or [{}])[0].get("message", {}) or {}
    return (msg.get("content") or ""), (d.get("timings") or {})


def load_done(path: pathlib.Path, key: str) -> tuple[list[dict], set]:
    rows = []
    if path.exists():
        for l in path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                rows.append(json.loads(l))
    return rows, {str(r.get(key)) for r in rows}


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


def cmmlu_extract(text: str) -> str:
    # robust: 答案: X  /  answer is X / first standalone A-D
    m = re.search(r"(?:答案|answer|选项)\s*(?:是|为|:|：)?\s*[\(\（]?([A-D])", text, re.I)
    if m:
        return m.group(1).upper()
    m = re.search(r"(?<![A-Za-z])([A-D])(?![A-Za-z])", text)
    if m:
        return m.group(1).upper()
    return next((ch for ch in text.upper() if ch in "ABCD"), "")


def run_cmmlu():
    rows = [json.loads(l) for l in (DATA / "cmmlu_150.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    out = OUT / f"{NAME}_cmmlu.jsonl"
    done_rows, done = load_done(out, "id")
    t0 = time.time()
    with out.open("a" if done else "w", encoding="utf-8") as f:
        for i, r in enumerate(rows, 1):
            if str(r["id"]) in done:
                continue
            prompt = ("以下是关于{topic}的单项选择题，请直接给出正确答案的选项。\n"
                      "题目：{q}\nA. {a}\nB. {b}\nC. {c}\nD. {d}\n答案：").format(
                topic=r["subject"], q=r["q"], a=r["A"], b=r["B"], c=r["C"], d=r["D"])
            resp, tim = ask(prompt, 8)
            pred = cmmlu_extract(resp)
            f.write(json.dumps({"id": r["id"], "subject": r["subject"], "prompt": prompt,
                                "response": resp, "answer": r["answer"],
                                "pred": pred, "ok": pred == r["answer"],
                                "timings": tim}, ensure_ascii=False) + "\n")
            f.flush()
            if i % 25 == 0 or i == len(rows):
                print(f"cmmlu {i}/{len(rows)} {time.time()-t0:.0f}s", flush=True)
    all_rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    acc = sum(1 for r in all_rows if r.get("ok")) / max(1, len(all_rows))
    print(f"DONE cmmlu n={len(all_rows)} acc={acc:.4f}", flush=True)


def run_gsm():
    rows = [json.loads(l) for l in (DATA / "gsm8k_100.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    out = OUT / f"{NAME}_gsm8k100.jsonl"
    done_rows, done = load_done(out, "id")
    t0 = time.time()
    with out.open("a" if done else "w", encoding="utf-8") as f:
        for i, r in enumerate(rows, 1):
            if str(r["id"]) in done:
                continue
            resp, tim = ask(r["question"], 320)
            nums = re.findall(r"-?\d+(?:\.\d+)?", resp.replace(",", ""))
            pred = float(nums[-1]) if nums else None
            m = re.search(r"-?\d+(?:\.\d+)?", r["answer"].split("####")[-1].replace(",", ""))
            gold = float(m.group()) if m else None
            ok = (pred is not None and gold is not None and abs(pred - gold) < 1e-6)
            f.write(json.dumps({"id": r["id"], "question": r["question"], "answer": r["answer"],
                                "gold": gold, "pred": pred, "response": resp, "ok": ok,
                                "timings": tim}, ensure_ascii=False) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(rows):
                print(f"gsm {i}/{len(rows)} {time.time()-t0:.0f}s", flush=True)
    all_rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    acc = sum(1 for r in all_rows if r.get("ok")) / max(1, len(all_rows))
    print(f"DONE gsm n={len(all_rows)} acc={acc:.4f}", flush=True)


def run_ifeval():
    rows = [json.loads(l) for l in (DATA / "ifeval_150.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    out = OUT / f"{NAME}_ifeval.jsonl"
    done_rows, done = load_done(out, "key")
    t0 = time.time()
    with out.open("a" if done else "w", encoding="utf-8") as f:
        for i, r in enumerate(rows, 1):
            if str(r["key"]) in done:
                continue
            budget = adaptive_budget(r, len(TOK.encode(r["prompt"]).ids))
            resp, tim = ask(r["prompt"], budget)
            f.write(json.dumps({"id": str(r["key"]), "key": r["key"], "prompt": r["prompt"],
                                "response": resp, "instruction_id_list": r["instruction_id_list"],
                                "kwargs": r["kwargs"], "max_new_budget": budget,
                                "timings": tim}, ensure_ascii=False) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(rows):
                print(f"ifeval {i}/{len(rows)} {time.time()-t0:.0f}s", flush=True)
    print(f"DONE ifeval n={len([l for l in out.read_text(encoding='utf-8').splitlines() if l.strip()])}", flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="cmmlu,gsm,ifeval")
    a = ap.parse_args()
    for w in a.which.split(","):
        if w == "cmmlu":
            run_cmmlu()
        elif w == "gsm":
            run_gsm()
        elif w == "ifeval":
            run_ifeval()
    print("ALL_DONE", flush=True)
