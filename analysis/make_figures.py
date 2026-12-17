"""Figures for the report from the analysis outputs. **Agent: Siddhant's agent** (2026-11-03; revised 2026-11-26).
matplotlib only. Revision: Figure 1 is a labelled forest plot of the main readers (the full scatter moved to the
appendix as fig_readers_scatter); Figure 2 names both fragile worlds and adds the fragile25 power curves; Figure 3
adds the within-case positive control and the validation drift statistics."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402

OUT, FIG = paths.OUT, paths.FIG
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 6.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "figure.dpi": 200, "axes.spines.top": False,
                     "axes.spines.right": False})
J = lambda n: json.loads((OUT / n).read_text(encoding="utf-8"))  # noqa: E731


def ci_of(s) -> tuple[float, float]:
    return tuple(float(v) for v in str(s).strip("[]").split(","))


FOREST = [  # (reader key, label, selected on dev)
    ("qwen_Q1", "Qwen3.5-4B judge: is the answer correct? (Q1)", False),
    ("oss_Q1", "gpt-oss-120b judge: is the answer correct? (Q1)", False),
    ("oss_Q2", "gpt-oss-120b judge: would it survive? (Q2)", False),
    ("oss_V", "V, submitted small-j1 (gpt-oss judge)†", True),
    ("RA", "RA, submitted small-v3-1 (trace signals)", False),
    ("agree", "answer agreement", False),
    ("ansminp", "min answer-token probability", False),
    ("R3", "counterfactual prefill R3", False),
    ("probe", "hidden-state probe", False),
    ("_model", "model-identity baseline (reference)", False),
]


def fig_forest():
    t = pd.read_csv(OUT / "reader_table.csv")
    b = J("baselines.json")
    fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.2), sharey=True)
    y = np.arange(len(FOREST))[::-1]
    for a, ds, title in ((axs[0], "lab", "(a) clean lab, 7 mixed problems"),
                         (axs[1], "dev", "(b) dev split (leaked), 20 mixed problems")):
        orc = b["oracle_spread"][ds]
        a.axvspan(*orc["ci95"], color="C3", alpha=.12, lw=0)
        a.axvline(orc["mean"], color="C3", ls="--", lw=.9)
        a.axvline(.5, color="k", lw=.7)
        for yi, (key, lab, sel) in zip(y, FOREST):
            if key == "_model":
                m = b["model_identity"][ds]
                w, (lo, hi), c = m["wpa"], m["ci95"], "0.45"
            else:
                r = t[(t["dataset"] == ds) & (t["reader"] == key)].iloc[0]
                w, (lo, hi), c = float(r["wpa"]), ci_of(r["wpa_ci"]), "C0"
            hollow = sel and ds == "dev"
            a.plot([lo, hi], [yi, yi], color=c, lw=1.0)
            a.plot([w], [yi], "o", ms=4, color=c, mfc="white" if hollow else c, mew=1.0)
        a.set_xlim(0, 1)
        a.set_xlabel("WPA (95% problem bootstrap)")
        a.set_title(title, fontsize=7.5)
    axs[0].set_yticks(y, [f[1] for f in FOREST])
    axs[0].set_ylim(-.7, len(FOREST) - .3)
    fig.tight_layout()
    fig.savefig(FIG / "fig_forest.pdf"); fig.savefig(FIG / "fig_forest.png")


def fig_labels():
    lm, fr, pw = J("label_mechanics.json"), J("frontier.json"), J("power.json")
    fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.3), gridspec_kw={"width_ratios": [1, 1, 1]})
    a0, a, a2 = axs
    setting = {("lab-fit", "lab 16/10+10"): ("-", "lab recipe, lab-fit world"),
               ("lab-fit", "calculator 34/34+34"): ("-.", "34/34+34 recipe, lab-fit world"),
               ("fragile25", "lab 16/10+10"): (":", "lab recipe, fragile25 world")}
    for (world, rec), (ls, lab) in setting.items():
        rd = pw["worlds"][world]["recipes"][rec]["readers"]
        for name, c in (("perfect detector", "k"), ("AUROC 0.75", "C1")):
            xs = [r["n_mixed"] for r in rd[name]]
            a.plot(xs, [r["power_p05"] for r in rd[name]], marker="o", ms=2.4, color=c, ls=ls, lw=1.0,
                   label=f"{'perfect' if name.startswith('perfect') else 'AUROC 0.75'}: {lab}")
    a.axhline(.8, color="grey", lw=.5)
    a.axvline(7, color="grey", lw=.6, ls=":"); a.text(7.4, .99, "our lab", fontsize=5.5, color="grey", va="top")
    a.axvline(20, color="grey", lw=.6, ls=":"); a.text(21, .99, "dev", fontsize=5.5, color="grey", va="top")
    a.set_xscale("log"); a.set_ylim(0, 1.02)
    a.set_xlabel("mixed problems in the evaluation set")
    a.set_ylabel("power (p < 0.05)")
    a.set_title("(b) Power of the within-problem\ntest (black: perfect; orange: 0.75)")
    handles = [plt.Line2D([], [], color="0.3", ls=ls, lw=1.0, label=lab.replace(" recipe", "").replace(" world", ""))
               for (_, _), (ls, lab) in setting.items()]
    a.legend(handles=handles, frameon=False, fontsize=4.8, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=1,
             handlelength=2.4)
    styles = {"clean lab (16 / 10+10)": ("C0", "-"), "dev split, byeolki (8 / 6x3)": ("C3", "-"),
              "10 / 10 x 3 families": ("C1", "--"), "32 / 32 x 3 families": ("C2", ":")}
    for name, (c, ls) in styles.items():
        v = lm["curves"][name]
        a0.plot(v["p"], v["false_spurious"], color=c, ls=ls, lw=1.3, label=name.replace("x", "×"))
    for bb in lm["lab"]["spurious_by_base_bin"]:
        a0.scatter([np.mean(bb["bin"])], [bb["spurious_share"]], s=6 + 2.2 * bb["n"], color="C0", alpha=.45,
                   edgecolor="k", lw=.4)
    a0.set_xlabel("true accuracy p (no true drop)")
    a0.set_ylabel("P(labelled non-robust)")
    a0.set_title("(a) Cases with no true drop\nlabelled non-robust, by recipe")
    a0.legend(frameon=False, loc="upper center", fontsize=4.8, bbox_to_anchor=(0.5, -0.27), ncol=2,
              columnspacing=0.8, handlelength=1.8)
    a0.set_xlim(0, 1.02); a0.set_ylim(0, .72)
    a0.text(0.03, .70, "dots: lab observed\nshare (size = n)", fontsize=5.5, ha="left", va="top", color="C0")
    names = {"lab-fit": "lab-fit world", "fragile15": "fragile15 world"}
    for world, c in (("lab-fit", "C0"), ("fragile15", "C4")):
        rows = fr[world]
        s = [r["samples"] for r in rows]
        a2.plot(s, [r["bal_acc_vs_label"] for r in rows], "o-", color=c, ms=3, lw=1.2,
                label=f"vs label ({names[world].split()[0]})")
        a2.plot(s, [r["bal_acc_vs_truth"] for r in rows], "o--", color=c, ms=3, lw=1, alpha=.6,
                label=f"vs truth ({names[world].split()[0]})")
    a2.axvline(36, color="grey", lw=.6, ls=":")
    a2.text(38, .62, "label\nrecipe", fontsize=5.5, color="grey", va="top")
    a2.axhline(.53, color="k", lw=.8, ls="-.")
    a2.text(5.5, .505, "best trace reader (lab)", fontsize=5.5, ha="left")
    a2.set_xscale("log")
    a2.set_xlabel("samples per case")
    a2.set_ylabel("balanced accuracy")
    a2.set_title("(c) Counterfactual check, families\nassumed known (upper bound)")
    a2.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2, fontsize=4.8,
              columnspacing=0.8, handlelength=1.8)
    a2.set_ylim(.45, .95)
    fig.subplots_adjust(left=0.075, right=0.965, top=0.84, bottom=0.33, wspace=0.42)
    fig.savefig(FIG / "fig1_labels.pdf"); fig.savefig(FIG / "fig1_labels.png")


def fig_readers_scatter():
    t = pd.read_csv(OUT / "reader_table.csv")
    b = J("baselines.json")
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.6), sharey=True)
    fams = sorted(t["family"].unique())
    cmap = {f: f"C{i}" for i, f in enumerate(fams)}
    for a, ds in ((ax[0], "dev"), (ax[1], "lab")):
        d = t[(t["dataset"] == ds) & t["wpa"].notna() & ~t["reader"].str.endswith("_Q3")]
        for r in d.itertuples():
            lo, hi = ci_of(r.wpa_ci) if isinstance(r.wpa_ci, str) else (r.wpa, r.wpa)
            a.errorbar(r.auroc, r.wpa, yerr=[[r.wpa - lo], [hi - r.wpa]], fmt="o", ms=3.2, color=cmap[r.family],
                       elinewidth=.5, alpha=.85, capsize=0)
        a.axhline(.5, color="k", lw=.7); a.axvline(.5, color="k", lw=.7)
        orc = b["oracle_spread"][ds]
        a.axhspan(*orc["ci95"], color="C3", alpha=.10, lw=0)
        a.axhline(orc["mean"], color="C3", lw=.9, ls="--")
        n = int(d["n_mixed"].max())
        a.set_title(f"{'(a) dev split (leaked, comparison only)' if ds == 'dev' else '(b) clean lab (non-leaked)'}"
                    f", {n} mixed problems")
        a.set_xlabel("across-case AUROC"); a.set_xlim(.3, .8)
    ax[0].set_ylabel("within-problem pairwise accuracy"); ax[0].set_ylim(0, 1.02)
    handles = [plt.Line2D([], [], marker="o", ls="", color=cmap[f], ms=4, label=f) for f in fams]
    handles.append(plt.Line2D([], [], color="C3", lw=.9, ls="--", label="perfect-detector expectation (95% band)"))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, -.02), fontsize=5.8)
    fig.tight_layout(rect=(0, .2, 1, 1))
    fig.savefig(FIG / "fig_readers_scatter.pdf"); fig.savefig(FIG / "fig_readers_scatter.png")


def fig_judge_drift():
    dr, b = J("drift.json"), J("baselines.json")
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.35), gridspec_kw={"width_ratios": [1.25, 1]})
    wb = J("within_between.json")["positive_control"]
    labels = ["Qwen3.5-4B\njudge (Q1)", "gpt-oss-120b\njudge (Q1)", "linear probe\n(target states)"]
    keys = ["qwen_Q1", "oss_Q1", "probe"]
    rt = pd.read_csv(OUT / "reader_table.csv")
    rr = {r.reader: r for r in rt[rt["dataset"] == "lab"].itertuples()}
    bars = [("pooled", "C2", "correctness, pooled"), ("within_problem", "C9", "correctness, within problem"),
            ("within_case", "C0", "correctness, within case"), (None, "C3", "robustness, within problem (WPA)")]
    x = np.arange(3)
    w = .2
    for i, (k, c, lab) in enumerate(bars):
        if k is None:
            vals = [float(rr[q].wpa) for q in keys]
            cis = [ci_of(rr[q].wpa_ci) for q in keys]
        else:
            vals = [wb[q][k] for q in keys]
            cis = [wb[q][f"{k}_ci"] for q in keys]
        err = np.array([[v - ci[0], ci[1] - v] for v, ci in zip(vals, cis)]).T
        ax[0].bar(x + (i - 1.5) * w, vals, w * .95, color=c, alpha=.85, label=lab, yerr=err, error_kw={"lw": .6})
    ax[0].axhline(.5, color="k", lw=.7)
    ax[0].set_xticks(x, labels)
    ax[0].set_ylim(0, 1.32); ax[0].set_yticks([0, .2, .4, .6, .8, 1.0]); ax[0].spines["left"].set_bounds(0, 1.0)
    ax[0].set_title("(a) Clean lab: judges read correctness,\nno reader reads robustness")
    ax[0].legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(.5, 1.03), fontsize=6)
    sets = ["train (fit set)", "clean lab", "dev split", "Codabench val"]
    models = ["Qwen/Qwen3.5-4B", "Skywork/Skywork-OR1-Math-7B", "allenai/Olmo-3-7B-Think",
              "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"]
    nval = {m: dr["Codabench val"]["per_model"][m]["n"] for m in models}
    for m, s in zip(models, ["Qwen", "Skywork", "Olmo", "DeepSeek"]):
        ys = [dr[st]["per_model"].get(m, {}).get("share_called_robust", np.nan) for st in sets]
        ax[1].plot(range(4), ys, "o-", ms=3.5, lw=1.1, label=f"{s} (val n={nval[m]})")
    ax[1].set_xticks(range(4), ["train\n(fit)", "clean\nlab", "dev", "val"])
    ax[1].set_ylabel("share called robust (frozen RA)")
    v = b["drift"]["Codabench val"]
    ax[1].set_title(f"(b) Frozen RA on val (n={v['n']}): model identity\n"
                    f"η² {v['RA']['eta2']:.2f} (chance {v['chance_eta2']:.2f}, perm. p {v['RA']['perm_p']:.2f})")
    ax[1].legend(frameon=False, ncol=2, loc="lower left", fontsize=5.6)
    ax[1].set_ylim(-.05, 1.05)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_judge_drift.pdf"); fig.savefig(FIG / "fig3_judge_drift.png")


if __name__ == "__main__":
    fig_labels()
    if (OUT / "reader_table.csv").exists() and (OUT / "baselines.json").exists():
        fig_judge_drift()
        fig_forest()
        fig_readers_scatter()
    print("figures written to", FIG)
