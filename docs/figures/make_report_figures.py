"""Figures for docs/extended-report.md. CPU only, reads the released result files, writes PNGs next to itself.

    python docs/figures/make_report_figures.py

Works from the public archive (reads `outputs/`) and from our working folder (reads `out/`).
"""
from __future__ import annotations

import ast
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "outputs" if (ROOT / "outputs").is_dir() else ROOT / "out"
DATA = ROOT / "docs" / "data"

# Validated default categorical slots (light mode), plus neutral inks.
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, INK2, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#d9d9d9"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 10, "axes.titlesize": 11,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2,
    "font.family": "DejaVu Sans",
})


def load(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def save(fig, name):
    fig.savefig(HERE / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", HERE / name)


# ---------------------------------------------------------------- 1. one problem, three models, three labels
def fig_label_example():
    lab = pd.read_csv(OUT / "lab_rows_mechanics.csv")
    d = lab[lab.problem_id == "de06aa61e78c7081"].copy()
    names = {"Qwen/Qwen3.5-4B": "Qwen3.5-4B", "Skywork/Skywork-OR1-Math-7B": "Skywork-OR1-7B",
             "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B": "DeepSeek-R1-8B"}
    lab_word = {"robust": "robust", "spurious": "non-robust", "unlabeled": "unlabelled"}
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    conds = [("base_acc", "original\n(16 samples)", "c0", 16), ("acc_distractor", "distractor\n(10 samples)", "cd", 10),
             ("acc_rephrase", "rephrase\n(10 samples)", "cr", 10)]
    colors = [BLUE, ORANGE, AQUA]
    x = np.arange(len(conds))
    for i, (m, c) in enumerate(zip(["Qwen/Qwen3.5-4B", "Skywork/Skywork-OR1-Math-7B",
                                    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"], colors)):
        r = d[d.model == m].iloc[0]
        ys = [r[k] for k, *_ in conds]
        ax.plot(x + (i - 1) * 0.06, ys, "-o", color=c, markersize=8, markeredgecolor="white", markeredgewidth=1.5,
                label=f"{names[m]}: drop {r.max_drop:+.3f} -> {lab_word[r.label]}")
        for xi, (k, _, ck, n) in list(zip(x, conds))[1:]:
            ax.annotate(f"{int(r[ck])}/{n}", (xi + (i - 1) * 0.06, r[k]), textcoords="offset points",
                        xytext=(10, -3), fontsize=8, color=INK2)
    ax.annotate("10/16 for all three", (0, 0.625), textcoords="offset points", xytext=(0, 12), ha="center",
                fontsize=8, color=INK2)
    ax.set_xticks(x, [c[1] for c in conds])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("accuracy")
    ax.set_title("One clean-lab problem (HMMT Feb 2026), same base accuracy 10/16, three different labels", loc="left")
    ax.legend(loc="lower left", fontsize=8.5)
    save(fig, "fig_label_example.png")


# ---------------------------------------------------------------- 2. false non-robust rate by recipe
def fig_label_noise():
    lm = load("label_mechanics.json")
    curves = lm["curves"]
    keys = [("clean lab (16 / 10+10)", "our lab, 16 / 10 x 2", BLUE),
            ("dev split, byeolki (8 / 6x3)", "dev, 8 / 6 x 3", ORANGE),
            ("10 / 10 x 5 families", "10 / 10 x 5", VIOLET),
            ("32 / 32 x 3 families", "32 / 32 x 3", AQUA)]
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    for k, lbl, c in keys:
        cv = curves[k]
        ax.plot(cv["p"], cv["false_spurious"], color=c, label=lbl)
    lab = pd.read_csv(OUT / "lab_rows_mechanics.csv")
    ax.set_xlabel("true accuracy p (no true drop under any perturbation)")
    ax.set_ylabel("P(labelled non-robust)")
    ax.set_title("A case that is truly robust is often labelled non-robust", loc="left")
    ax.set_ylim(0, None)
    ax.legend(title="recipe  n0 / nf x families", fontsize=8.5, title_fontsize=8.5)
    save(fig, "fig_label_noise.png")


# ---------------------------------------------------------------- 3. forest plot of WPA with the oracle band
def _ci(s):
    return ast.literal_eval(s) if isinstance(s, str) else [np.nan, np.nan]


def fig_forest():
    rt = pd.read_csv(OUT / "reader_table.csv")
    bl = load("baselines.json")
    readers = [("qwen_Q1", "Qwen3.5-4B judge, Q1 (correct?)"), ("oss_Q1", "gpt-oss-120b judge, Q1 (correct?)"),
               ("oss_Q2", "gpt-oss-120b judge, Q2 (survive?)"), ("oss_V", "V, submitted small-j1 (dev-selected)"),
               ("probe", "hidden-state probe"), ("RA", "RA, submitted small-v3-1"), ("agree", "answer agreement"),
               ("R3", "counterfactual prefill R3")]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True)
    for ax, ds, title in [(axes[0], "lab", "clean lab (7 mixed problems)"), (axes[1], "dev", "dev, leaked (20 mixed problems)")]:
        o = bl["oracle_spread"][ds]
        ax.axvspan(o["ci95"][0], o["ci95"][1], color=BAND, alpha=0.6, lw=0, label="perfect detector, 95% range")
        ax.axvline(o["mean"], color=INK2, ls="--", lw=1.2, label=f"perfect detector, expected ({o['mean']:.2f})")
        ax.axvline(0.5, color=INK, lw=0.8)
        for i, (r, lbl) in enumerate(readers):
            row = rt[(rt.dataset == ds) & (rt.reader == r)].iloc[0]
            lo, hi = _ci(row.wpa_ci)
            y = len(readers) - i
            ax.plot([lo, hi], [y, y], color=BLUE, lw=2)
            hollow = r == "oss_V" and ds == "dev"
            ax.plot(row.wpa, y, "o", color=BLUE, markersize=8, markerfacecolor="white" if hollow else BLUE,
                    markeredgecolor=BLUE if hollow else "white", markeredgewidth=1.5)
        mi = bl["model_identity"][ds]
        ax.plot(mi["wpa"], 0, "s", color=INK2, markersize=7)
        ax.plot(mi["ci95"], [0, 0], color=INK2, lw=2)
        ax.set_title(title, loc="left")
        ax.set_xlim(-0.02, 1.02)
        ax.set_xlabel("WPA, 95% problem bootstrap")
    axes[0].set_yticks(list(range(len(readers), 0, -1)) + [0], [l for _, l in readers] + ["model-identity baseline"])
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, [x.replace(" (0.56)", "") for x in l], loc="lower center", ncol=2, fontsize=8,
               bbox_to_anchor=(0.6, -0.04))
    fig.suptitle("No reader shows a within-problem robustness signal that survives Holm correction", x=0.02, ha="left",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "fig_forest.png")


# ---------------------------------------------------------------- 4. positive control: correctness vs robustness
def fig_positive_control():
    wb = load("within_between.json")["positive_control"]
    rt = pd.read_csv(OUT / "reader_table.csv")
    items = [("qwen_Q1", "Qwen3.5-4B judge\nQ1"), ("oss_Q1", "gpt-oss-120b judge\nQ1"), ("probe", "hidden-state\nprobe")]
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    w = 0.2
    x = np.arange(len(items))
    for j, (key, lbl, c) in enumerate([("pooled", "correctness, pooled", BLUE),
                                        ("within_problem", "correctness, within problem", ORANGE),
                                        ("within_case", "correctness, within case", AQUA)]):
        vals = [wb[k][key] for k, _ in items]
        ax.bar(x + (j - 1.5) * w, vals, w - 0.02, color=c, label=lbl)
    rob = [rt[(rt.dataset == "lab") & (rt.reader == k)].iloc[0].wpa for k, _ in items]
    ax.bar(x + 1.5 * w, rob, w - 0.02, color="white", edgecolor=INK2, hatch="///", label="robustness WPA, lab")
    ax.axhline(0.5, color=INK, lw=0.8)
    ax.set_xticks(x, [l for _, l in items])
    ax.set_ylim(0, 1)
    ax.set_ylabel("AUROC / WPA")
    ax.set_title("Correctness is readable; within-problem robustness is not detected (clean lab)", loc="left")
    ax.legend(fontsize=8, ncol=2, loc="upper right")
    save(fig, "fig_positive_control.png")


# ---------------------------------------------------------------- 5. power
def fig_power():
    p = load("power.json")["worlds"]["lab-fit"]["recipes"]
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    for recipe, ls, rlbl in [("lab 16/10+10", "-", "our lab recipe 16 / 10 x 2"),
                             ("calculator 34/34+34", "--", "calculator recipe 34 / 34 x 2")]:
        for reader, c, lbl in [("perfect detector", BLUE, "perfect detector"), ("AUROC 0.75", ORANGE, "reader, AUROC 0.75")]:
            pts = p[recipe]["readers"][reader]
            ax.plot([q["n_mixed"] for q in pts], [q["power_p05"] for q in pts], linestyle=ls, color=c, marker="o",
                    markersize=6, markeredgecolor="white", label=f"{lbl}, {rlbl}")
    ax.axhline(0.8, color=INK2, lw=0.8, ls=":")
    ax.text(6.2, 0.82, "power 0.8", fontsize=8, color=INK2)
    ax.axvline(7, color=INK2, lw=0.8)
    ax.text(7.5, 0.02, "our lab: 7", fontsize=8, color=INK2)
    ax.axvline(20, color=INK2, lw=0.8)
    ax.text(21, 0.02, "dev: 20", fontsize=8, color=INK2)
    ax.set_xscale("log")
    ax.set_xticks([7, 20, 50, 100, 200], ["7", "20", "50", "100", "200"])
    ax.set_xlabel("mixed problems in the evaluation set")
    ax.set_ylabel("power (one-sided p < 0.05)")
    ax.set_ylim(0, 1.04)
    ax.set_title("Lab-fit world: a perfect detector usually goes undetected", loc="left")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    save(fig, "fig_power.png")


# ---------------------------------------------------------------- 6. timeline of Codabench uploads
def fig_timeline():
    rows = list(csv.DictReader((DATA / "codabench_submissions.csv").open(encoding="utf-8")))
    rows = [r for r in rows if r["n_cases"] == "14"]
    seen, pts = set(), []
    for r in rows:
        key = (r["name"], r["codabench_id"])
        if key in seen:
            continue
        seen.add(key)
        pts.append(r)
    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    ax.axhline(7, color=INK2, lw=1, ls="--")
    ax.text(-0.4, 6.75, "constant: 7/14", fontsize=8, color=INK2, ha="left", va="top")
    for i, r in enumerate(pts):
        c = INK2 if "constant" in r["method"] else BLUE
        ax.plot(i, int(r["correct"]), "o", color=c, markersize=9, markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(r["correct"], (i, int(r["correct"])), textcoords="offset points", xytext=(0, 8), ha="center",
                    fontsize=8, color=INK)
    names = [r["name"].replace("small-always-false", "small-always-\nfalse") for r in pts]
    names = [n + (" (re-upload)" if i and n in names[:i] else "") for i, n in enumerate(names)]
    ax.set_xticks(range(len(pts)), [f"{n}\n{r['date'][5:]}" for n, r in zip(names, pts)], fontsize=7.5,
                  rotation=30, ha="right")
    ax.set_ylim(5, 11)
    ax.set_yticks([5, 6, 7, 8, 9, 10, 11])
    ax.set_ylabel("correct of 14 (Small val)")
    ax.set_title("Every upload sits within two cases of a constant", loc="left")
    save(fig, "fig_timeline.png")


if __name__ == "__main__":
    fig_label_example()
    fig_label_noise()
    fig_forest()
    fig_positive_control()
    fig_power()
    fig_timeline()
