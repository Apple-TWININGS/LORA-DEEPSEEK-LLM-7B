# -*- coding: utf-8 -*-
"""Official IFEval scoring for the full 541-prompt set (runs locally, no GPU).

Uses the Google Research `instruction_following_eval` evaluator. Run from the repo
root (or pass all paths explicitly):

  python ops/eval/_ds7b_full_ifeval_score.py \
    --responses  /path/to/chenshen_chat_v2_bf16_ifeval_full.jsonl \
    --out-dir    /path/to/out \
    --input      /path/to/official/input_data.jsonl \
    --official-dir /path/to/official/instruction_following_eval \
    --nltk-data  /path/to/nltk_data

The responses JSONL must contain {"prompt": ..., "response": ...} per row (extra fields ok).
Outputs: official_{strict,loose}.jsonl, ifeval_summary.json.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import io
import json
import os
import pathlib
import sys
import types


def setup_official(official_dir: pathlib.Path):
    pkg = types.ModuleType("instruction_following_eval")
    pkg.__path__ = [str(official_dir)]
    sys.modules["instruction_following_eval"] = pkg
    from instruction_following_eval import evaluation_lib  # noqa: E402
    return evaluation_lib


def summarize(outs):
    prompt_ok = sum(1 for o in outs if o.follow_all_instructions)
    instr_total = sum(len(o.instruction_id_list) for o in outs)
    instr_ok = sum(sum(o.follow_instruction_list) for o in outs)
    tier0 = collections.defaultdict(lambda: [0, 0])
    tier1 = collections.defaultdict(lambda: [0, 0])
    for o in outs:
        for iid, ok in zip(o.instruction_id_list, o.follow_instruction_list):
            tier0[iid.split(":")[0]][0] += int(ok)
            tier0[iid.split(":")[0]][1] += 1
            tier1[iid][0] += int(ok)
            tier1[iid][1] += 1
    return {
        "prompt_total": len(outs),
        "prompt_correct": prompt_ok,
        "prompt_accuracy": prompt_ok / len(outs),
        "instruction_total": instr_total,
        "instruction_correct": instr_ok,
        "instruction_accuracy": instr_ok / instr_total,
        "tier0": {k: {"correct": v[0], "total": v[1], "accuracy": v[0] / v[1]} for k, v in sorted(tier0.items())},
        "tier1": {k: {"correct": v[0], "total": v[1], "accuracy": v[0] / v[1]} for k, v in sorted(tier1.items())},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses", required=True, help="full output JSONL (prompt,response fields)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--input", default=".cache/external_ifeval_bbh/data/ifeval/input_data.jsonl")
    ap.add_argument("--official-dir", default=".cache/external_ifeval_bbh/official_ifeval")
    ap.add_argument("--nltk-data", default=".cache/external_ifeval_bbh/nltk_data")
    a = ap.parse_args()
    if a.nltk_data:
        os.environ["NLTK_DATA"] = str(pathlib.Path(a.nltk_data).resolve())
    out_dir = pathlib.Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in pathlib.Path(a.responses).read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(rows) != 541:
        raise SystemExit(f"expected 541 rows, got {len(rows)}")
    if len({r["prompt"] for r in rows}) != 541:
        raise SystemExit("duplicate prompts in responses")
    # Read both JSONL files ourselves as UTF-8. The official readers use the
    # interpreter's default encoding, which is GBK on a Chinese Windows box.
    resp_file = out_dir / "ifeval_responses.jsonl"
    resp_file.write_text("".join(json.dumps({"prompt": r["prompt"], "response": r["response"]}, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    evaluation_lib = setup_official(pathlib.Path(a.official_dir).resolve())
    raw_inputs = [json.loads(l) for l in pathlib.Path(a.input).read_text(encoding="utf-8").splitlines() if l.strip()]
    inputs = [evaluation_lib.InputExample(key=r["key"], instruction_id_list=r["instruction_id_list"], prompt=r["prompt"], kwargs=r["kwargs"]) for r in raw_inputs]
    p2r = {r["prompt"]: r["response"] for r in rows}
    if len(inputs) != 541 or len(p2r) != 541:
        raise SystemExit(f"bad counts: inputs={len(inputs)} responses={len(p2r)}")
    missing = [i.prompt[:60] for i in inputs if i.prompt not in p2r]
    if missing:
        raise SystemExit(f"{len(missing)} official prompts missing from responses, e.g. {missing[:3]}")
    print(f"inputs={len(inputs)} responses={len(p2r)}")

    summary = {"responses": str(a.responses), "n": len(rows), "evaluator": "google-research instruction_following_eval"}
    for name, func in [("strict", evaluation_lib.test_instruction_following_strict),
                       ("loose", evaluation_lib.test_instruction_following_loose)]:
        outs = [func(inp, p2r) for inp in inputs]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            evaluation_lib.print_report(outs)
        report = buf.getvalue()
        with (out_dir / f"official_{name}.jsonl").open("w", encoding="utf-8") as f:
            for o in outs:
                d = {attr: getattr(o, attr) for attr in dir(o) if not attr.startswith("_")}
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        s = summarize(outs)
        summary[name] = s
        print(f"=== {name} ===")
        print(report)
    (out_dir / "ifeval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"strict {summary['strict']['prompt_correct']}/{summary['strict']['prompt_total']} = {summary['strict']['prompt_accuracy']:.4f}; "
          f"loose {summary['loose']['prompt_correct']}/{summary['loose']['prompt_total']} = {summary['loose']['prompt_accuracy']:.4f}")


if __name__ == "__main__":
    main()
