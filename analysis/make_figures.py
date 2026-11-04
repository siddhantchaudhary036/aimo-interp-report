"""Figures for the report from writeup/out/*.json|csv. **Agent: Siddhant's agent** (2026-11-03). matplotlib only."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

WU = Path(__file__).resolve().parent.parent
OUT = WU / "out"
FIG = WU / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 6.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "figure.dpi": 200, "axes.spines.top": False,
                     "axes.spines.right": False})
J = lambda n: json.loads((OUT / n).read_text(encoding="utf-8"))  # noqa: E731


def fig_labels():
    lm, fr, pw = J("label_mechanics.json"), J("frontier.json"), J("power.json")
    fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.75), gridspec_kw={"width_ratios": [1, 1, 1]})
    ax = [axs[0], axs[2]]
    a = axs[1]
    styles_p = {"perfect detector": ("k", "-"), "AUROC 0.85": ("C2", "--"), "AUROC 0.75": ("C1", "--"),
                "AUROC 0.65": ("C3", ":")}
    for rec, mk in (("lab 16/10+10", "o"), ("calculator 34/34+34", "s")):
        rd = pw["worlds"]["lab-fit"]["recipes"][rec]["readers"]
        for name, (c, ls) in styles_p.items():
            if rec.startswith("calc") and name not in ("perfect detector", "AUROC 0.75"):
                continue
            xs = [r["n_mixed"] for r in rd[name]]
            a.plot(xs, [r["power_p05"] for r in rd[name]], marker=mk, ms=2.8, color=c,
                   ls=ls if rec.startswith("lab") else "-.", lw=1.0,
                   label=f"{name}, {'lab recipe' if rec.startswith('lab') else '34/34/34'}")
    a.axvline(7, color="grey", lw=.6, ls=":"); a.text(7.4, .97, "our lab", fontsize=5.5, color="grey", va="top")
    a.axvline(20, color="grey", lw=.6, ls=":"); a.text(21, .97, "dev", fontsize=5.5, color="grey", va="top")
    a.set_xscale("log"); a.set_ylim(0, 1.02)
    a.set_xlabel("mixed problems in the evaluation set")
    a.set_ylabel("power ($p<0.05$)")
    a.set_title("(b) Even a perfect detector is\nhard to tell from chance")
    a.legend(frameon=False, fontsize=5.0, loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=2,
             handlelength=2.2, columnspacing=0.8)
    styles = {"clean lab (16 / 10+10)": ("C0", "-"), "dev split, byeolki (8 / 6x3)": ("C3", "-"),
              "10 / 10 x 3 families": ("C1", "--"), "32 / 32 x 3 families": ("C2", ":")}
    for name, (c, ls) in styles.items():
        v = lm["curves"][name]
        ax[0].plot(v["p"], v["false_spurious"], color=c, ls=ls, lw=1.3, label=name)
    for b in lm["lab"]["spurious_by_base_bin"]:
        x = np.mean(b["bin"])
        ax[0].scatter([x], [b["spurious_share"]], s=6 + 2.2 * b["n"], color="C0", alpha=.45, edgecolor="k", lw=.4)
    ax[0].set_xlabel("true accuracy $p$ (no true drop)")
    ax[0].set_ylabel("P(labelled non-robust)")
    ax[0].set_title("(a) A robust model labelled\nnon-robust by chance")
    ax[0].legend(frameon=False, loc="upper center", fontsize=5.0, bbox_to_anchor=(0.5, -0.34), ncol=2,
                 columnspacing=0.8)
    ax[0].set_xlim(0, 1.02)
    ax[0].set_ylim(0, .72)
    ax[0].text(0.03, .70, "dots: lab observed\nshare (size = n)", fontsize=5.5, ha="left", va="top", color="C0")
    for world, c in (("lab-fit", "C0"), ("fragile15", "C4")):
        rows = fr[world]
        s = [r["samples"] for r in rows]
        ax[1].plot(s, [r["bal_acc_vs_label"] for r in rows], "o-", color=c, ms=3, lw=1.2,
                   label=f"vs label ({world})")
        ax[1].plot(s, [r["bal_acc_vs_truth"] for r in rows], "o--", color=c, ms=3, lw=1, alpha=.6,
                   label=f"vs truth ({world})")
    ax[1].axvline(36, color="grey", lw=.6, ls=":")
    ax[1].text(38, .62, "label\nrecipe", fontsize=5.5, color="grey", va="top")
    ax[1].axhline(.53, color="k", lw=.8, ls="-.")
    ax[1].text(5.5, .505, "best trace reader (lab)", fontsize=5.5, ha="left")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("samples per case")
    ax[1].set_ylabel("balanced accuracy")
    ax[1].set_title("(c) Re-running the recipe agrees\nwith its own label at ~0.66")
    ax[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=2, fontsize=5.0,
                 columnspacing=0.8)
    ax[1].set_ylim(.45, .95)
    fig.subplots_adjust(left=0.075, right=0.965, top=0.84, bottom=0.36, wspace=0.42)
    fig.savefig(FIG / "fig1_labels.pdf"); fig.savefig(FIG / "fig1_labels.png")


def fig_readers():
    t = pd.read_csv(OUT / "reader_table.csv")
    lm = J("label_mechanics.json")
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.6), sharey=True)
    fams = sorted(t["family"].unique())
    cmap = {f: f"C{i}" for i, f in enumerate(fams)}
    ceils = {}
    for a, ds, ceil in ((ax[0], "dev", lm["dev"]["oracle_ceiling"]["oracle_expected_wpa"]),
                        (ax[1], "lab", lm["lab"]["oracle_ceiling"]["oracle_expected_wpa"])):
        d = t[(t["dataset"] == ds) & t["wpa"].notna() & ~t["reader"].str.endswith("_Q3")]
        for r in d.itertuples():
            lo, hi = [float(x) for x in str(r.wpa_ci).strip("[]").split(",")] if isinstance(r.wpa_ci, str) else (r.wpa, r.wpa)
            a.errorbar(r.auroc, r.wpa, yerr=[[r.wpa - lo], [hi - r.wpa]], fmt="o", ms=3.2, color=cmap[r.family],
                       elinewidth=.5, alpha=.85, capsize=0)
        a.axhline(.5, color="k", lw=.7)
        a.axvline(.5, color="k", lw=.7)
        a.axhline(ceil, color="C3", lw=.9, ls="--")
        ceils[ds] = ceil
        n = int(d["n_mixed"].max())
        a.set_title(f"{'(a) dev split (leaked, comparison only)' if ds == 'dev' else '(b) clean lab (non-leaked)'}"
                    f", {n} mixed problems")
        a.set_xlabel("across-case AUROC")
        a.set_xlim(.3, .8)
    ax[0].set_ylabel("within-problem pairwise accuracy")
    ax[0].set_ylim(0, 1.02)
    handles = [plt.Line2D([], [], marker="o", ls="", color=cmap[f], ms=4, label=f) for f in fams]
    handles.append(plt.Line2D([], [], color="C3", lw=.9, ls="--",
                              label=f"perfect detector ({ceils['dev']:.2f} / {ceils['lab']:.2f})"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.5, -.02))
    fig.tight_layout(rect=(0, .14, 1, 1))
    fig.savefig(FIG / "fig2_readers.pdf"); fig.savefig(FIG / "fig2_readers.png")


def fig_judge_drift():
    jr, dr = J("judge2_results.json"), J("drift.json")
    pr = J("probe_results.json")
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.3), gridspec_kw={"width_ratios": [1.25, 1]})
    wb = J("within_between.json")["positive_control"]
    labels = ["Qwen3.5-4B\njudge (Q1)", "gpt-oss-120b\njudge (Q1)", "linear probe\n(target states)"]
    keys = ["qwen_Q1", "oss_Q1", "probe"]
    corr = [wb[k]["pooled"] for k in keys]
    corr_ci = [wb[k]["pooled_ci"] for k in keys]
    corrw = [wb[k]["within_problem"] for k in keys]
    corrw_ci = [wb[k]["within_problem_ci"] for k in keys]
    rt = pd.read_csv(OUT / "reader_table.csv")
    rr = {r.reader: r for r in rt[rt["dataset"] == "lab"].itertuples()}
    rob = [float(rr[k].wpa) for k in keys]
    rob_ci = [[float(v) for v in str(rr[k].wpa_ci).strip("[]").split(",")] for k in keys]
    x = np.arange(3)
    for off, vals, cis, c, lab in ((-.27, corr, corr_ci, "C2", "correctness, pooled (AUROC)"),
                                   (0, corrw, corrw_ci, "C0", "correctness, within problem"),
                                   (.27, rob, rob_ci, "C3", "robustness, within problem")):
        err = np.array([[v - ci[0], ci[1] - v] for v, ci in zip(vals, cis)]).T
        ax[0].bar(x + off, vals, .26, color=c, alpha=.8, label=lab, yerr=err, error_kw={"lw": .6})
    ax[0].axhline(.5, color="k", lw=.7)
    ax[0].set_xticks(x, labels)
    ax[0].set_ylim(0, 1.3)
    ax[0].set_yticks([0, .2, .4, .6, .8, 1.0])
    ax[0].spines["left"].set_bounds(0, 1.0)
    ax[0].set_title("(a) Clean lab: readers see correctness, not robustness")
    ax[0].legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(.5, 1.02))
    sets = ["train (fit set)", "clean lab", "dev split", "Codabench val"]
    models = ["Qwen/Qwen3.5-4B", "Skywork/Skywork-OR1-Math-7B", "allenai/Olmo-3-7B-Think",
              "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"]
    short = ["Qwen", "Skywork", "Olmo", "DeepSeek"]
    for i, (m, s) in enumerate(zip(models, short)):
        ys = [dr[st]["per_model"].get(m, {}).get("share_called_robust", np.nan) for st in sets]
        ax[1].plot(range(4), ys, "o-", ms=3.5, lw=1.1, label=s)
    ax[1].set_xticks(range(4), ["train\n(fit)", "clean\nlab", "dev", "val"])
    ax[1].set_ylabel("share called robust (frozen RA)")
    e = dr["Codabench val"]["eta2_model_RA"]
    ax[1].set_title(f"(b) Frozen normalisers drift: model id\nexplains {e:.0%} of the score on val "
                    f"(train {dr['train (fit set)']['eta2_model_RA']:.0%})")
    ax[1].legend(frameon=False, ncol=2, loc="lower left")
    ax[1].set_ylim(-.05, 1.05)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_judge_drift.pdf"); fig.savefig(FIG / "fig3_judge_drift.png")


if __name__ == "__main__":
    fig_labels()
    fig_judge_drift()
    if (OUT / "reader_table.csv").exists():
        fig_readers()
    print("figures written to", FIG)
