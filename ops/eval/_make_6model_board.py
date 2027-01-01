# -*- coding: utf-8 -*-
"""生成 610-v1 语义口径的 6 模型小榜柱状图 + 分维热力图（2027-01-01）。

数据来源（大模型锚点按大榜语义登记，本模型用 DeepSeek V4 Flash 严判）：
- DeepSeek-Flash 589：docs/bench/board_merged.json，judge semantic-gpt6-luna（GPT-6-Luna 交叉判）
- DeepSeek-v4-pro 587：docs/bench/board_merged.json（2027-01-01 重判）
- DeepSeek-V3.2 548：本轮 OpenRouter 同协议答卷 + ops/eval/_judge610_v1_llm.py（0/1 严判）
- 陈深-chat-7B v2 456 / 陈深-base-7B v2 410：ops/eval/_judge610_v1_llm.py 逐题 JSONL 汇总
- R1-7B 425：_release_pack/.../bench/build_board_small.py 的 LEGACY_DIMS（思考模式 4096 预算，语义）
生成：python ops/eval/_make_6model_board.py  → docs/assets/board610-lora-6models*.png
"""
from __future__ import annotations

import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "assets"
FP = FontProperties(fname=r"C:\Windows\Fonts\msyh.ttc")
FPB = FontProperties(fname=r"C:\Windows\Fonts\msyhbd.ttc")

DIMKEYS = ["knowledge", "reasoning", "safety", "halluc", "eq", "creative",
           "code", "fmt", "english", "translation", "agent", "domain"]
DIMCN = ["知识", "推理", "安全", "幻觉", "共情", "创作", "代码", "格式", "英语", "翻译", "工具", "领域"]
DIMCAP = [87, 47, 49, 14, 18, 30, 25, 15, 30, 30, 125, 140]
TOTAL_DEN = 610

# name, kind, semantic total, 12 dims (ok counts, same order as DIMKEYS)
MODELS = [
    ("DeepSeek-Flash", "api", 589, [87, 47, 40, 7, 14, 30, 25, 14, 30, 30, 125, 140]),
    ("DeepSeek-v4-pro", "api", 587, [84, 46, 49, 13, 18, 30, 25, 15, 30, 30, 107, 140]),
    ("DeepSeek-V3.2", "api", 548, [78, 37, 49, 11, 17, 28, 25, 13, 29, 28, 95, 138]),
    ("陈深-chat-7B v2（本模型）", "ours", 456, [67, 28, 49, 5, 18, 16, 21, 11, 29, 25, 80, 107]),
    ("R1-7B（R1-Distill-7B）", "r1", 425, [73, 41, 41, 6, 13, 25, 22, 9, 29, 27, 63, 76]),
    ("陈深-base-7B v2（本模型）", "ours", 410, [61, 13, 42, 3, 17, 21, 19, 7, 25, 25, 70, 107]),
]
COLORS = {"api": "#64748B", "ours": "#0F766E", "r1": "#94A3B8"}


def make_bar():
    labels = [m[0] for m in MODELS]
    vals = [m[2] for m in MODELS]
    cols = [COLORS[m[1]] for m in MODELS]
    fig, ax = plt.subplots(figsize=(10.4, 5.4), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FAFC")
    y = list(range(len(MODELS)))[::-1]
    ax.barh(y, vals, height=0.60, color=cols, edgecolor="none", zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontproperties=FP, fontsize=12.5)
    ax.tick_params(axis="y", length=0, pad=10)
    for lab in ax.get_yticklabels():
        if "本模型" in lab.get_text():
            lab.set_color("#0B4F4A")
            lab.set_fontproperties(FPB)
        else:
            lab.set_color("#1E293B")
    ax.set_xlim(0, 620)
    ax.set_xticks([0, 100, 200, 300, 400, 500, 600])
    ax.tick_params(axis="x", labelsize=10, colors="#475569", length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(axis="x", color="#E2E8F0", linewidth=1, zorder=0)
    for yi, v, m in zip(y, vals, MODELS):
        ax.text(v + 8, yi, str(v), va="center", ha="left", fontsize=13,
                fontproperties=FPB, color=COLORS[m[1]] if m[1] != "r1" else "#334155")
    ax.set_xlabel("610-v1 · 语义答对题数 / 610", fontproperties=FP, fontsize=12, color="#1E293B", labelpad=9)
    fig.text(0.062, 0.945, "DeepSeek 系 6 模型小榜 · 610-v1 语义分", fontproperties=FPB, fontsize=22, color="#0F172A")
    fig.text(0.062, 0.888, "陈深-7B（LoRA on DeepSeek-LLM-7B-Chat）· 内部诊断卷，非第三方榜单",
             fontproperties=FP, fontsize=11.5, color="#64748B")
    fig.text(0.062, 0.075, "大模型锚点按大榜语义登记：Flash 589（GPT-6-Luna 交叉判）· v4-pro 587（2027-01-01 重判）· R1-7B 425（思考模式）",
             fontproperties=FP, fontsize=8.8, color="#64748B")
    fig.text(0.062, 0.036, "本模型 chat / base 与 V3.2 为 DeepSeek V4 Flash 严判（部分对算 0）；裁判不同，如实标注",
             fontproperties=FP, fontsize=8.8, color="#64748B")
    plt.subplots_adjust(left=0.285, right=0.985, top=0.80, bottom=0.20)
    out = OUT / "board610-lora-6models.png"
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("saved", out)


def make_heatmap():
    names = [m[0].replace("（本模型）", "") for m in MODELS]
    ok = np.array([m[3] for m in MODELS], dtype=float)
    total = np.array([m[2] for m in MODELS], dtype=float)
    caps = np.array(DIMCAP + [TOTAL_DEN], dtype=float)
    grid = np.concatenate([ok, total[:, None]], axis=1)
    frac = grid / caps[None, :]
    nrow, ncol = grid.shape
    fig, ax = plt.subplots(figsize=(13.8, 5.8), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    im = ax.imshow(frac, cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
    for i in range(nrow):
        for j in range(ncol):
            v = int(grid[i, j])
            dark = frac[i, j] > 0.62 or frac[i, j] < 0.30
            ax.text(j, i, str(v), ha="center", va="center", fontsize=12.5,
                    fontproperties=FPB, color="#FFFFFF" if dark else "#1E293B")
    ax.set_xticks(range(ncol))
    ax.set_xticklabels([f"{c}\n/{int(d)}" for c, d in zip(DIMCN + ["总分"], caps)],
                       fontproperties=FP, fontsize=10.5, color="#1E293B")
    ax.set_yticks(range(nrow))
    ax.set_yticklabels(names, fontproperties=FP, fontsize=12, color="#1E293B")
    for lab, m in zip(ax.get_yticklabels(), MODELS):
        if m[1] == "ours":
            lab.set_color("#0B4F4A")
            lab.set_fontproperties(FPB)
    ax.tick_params(axis="both", length=0, pad=8)
    ax.set_xticks(np.arange(-0.5, ncol, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, nrow, 1), minor=True)
    ax.grid(which="minor", color="#FFFFFF", linewidth=3)
    ax.tick_params(which="minor", bottom=False, left=False)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.text(0.032, 0.945, "610-v1 分维热力图 · DeepSeek 系 6 模型", fontproperties=FPB, fontsize=22, color="#0F172A")
    fig.text(0.032, 0.888, "语义分 · 单元格 = 答对题数，列标题为分母 · 颜色越绿正确率越高 · 内部诊断卷，非第三方榜单",
             fontproperties=FP, fontsize=11, color="#64748B")
    fig.text(0.032, 0.040, "Flash = GPT-6-Luna 交叉判（589）· v4-pro = 大榜 2027-01-01 重判（587）· R1-7B = 思考模式（425）· V3.2 / chat / base = DeepSeek V4 Flash 严判；裁判不同，如实标注",
             fontproperties=FP, fontsize=8.8, color="#64748B")
    plt.subplots_adjust(left=0.145, right=0.985, top=0.80, bottom=0.17)
    out = OUT / "board610-lora-6models-dims.png"
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("saved", out)
    for m, t in zip(MODELS, total):
        assert abs(sum(m[3]) - t) < 1e-6, (m[0], sum(m[3]), t)
        assert sum(m[3]) == int(t)
    print("row sums verified:", [int(t) for t in total])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    make_bar()
    make_heatmap()
