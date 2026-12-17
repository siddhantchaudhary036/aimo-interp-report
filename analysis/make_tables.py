"""Tables and in-text numbers for the report. **Agent: Siddhant's agent** (2026-11-03; revised 2026-11-26).

Writes, into the paper folder:
  numbers.tex            \\nm{key} macros for every computed number used in the text (one rounding rule everywhere)
  main_table.tex         Table: correctness vs robustness for the main readers
  reader_table.tex       Appendix B: every reader x dataset (z-scored and raw WPA; dagger = selected on dev)
  power_table.tex        Table: smallest number of mixed problems with power >= 0.8, by recipe and world
  sensitivity_table.tex  Appendix C: power over fragility rate x drop size
  probe_grid_table.tex   Appendix E: probe correctness AUROC over the readout grid
Rounding: half-up to the shown digits, applied to the value first rounded to 6 decimals (so 0.725 -> 0.73).
"""
from __future__ import annotations

import json
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402

OUT, TAB = paths.OUT, paths.TABLES
TAB.mkdir(parents=True, exist_ok=True)
J = lambda n: json.loads((OUT / n).read_text(encoding="utf-8"))  # noqa: E731
SELECTED = {"oss_S1", "oss_S2", "oss_V"}   # chosen on the leaked dev split (preregistration-judge-ship.md)


def f(x, d=2) -> str:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "--"
    q = Decimal(str(round(float(x), 6))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)
    s = f"{q:.{d}f}"
    if s == "-0." + "0" * d:
        return "0." + "0" * d
    return r"\ensuremath{-}" + s[1:] if s.startswith("-") else s


def ci(s, d=2) -> str:
    lo, hi = (float(v) for v in str(s).strip("[]").split(","))
    return f"[{f(lo, d)}, {f(hi, d)}]"


def pct(x) -> str:
    return f(100 * float(x), 0) + r"\%"


rt = pd.read_csv(OUT / "reader_table.csv")
R = {(r.dataset, r.reader): r for r in rt.itertuples()}
wb = J("within_between.json")
pc, md = wb["positive_control"], wb["mundlak"]
lm, pw, fr = J("label_mechanics.json"), J("power.json"), J("frontier.json")
rel, jr, pr, b = J("relabel_results.json"), J("judge2_results.json"), J("probe_results.json"), J("baselines.json")
dr = J("drift.json")
ps = J("power_sensitivity.json") if (OUT / "power_sensitivity.json").exists() else None


def pw_at(world, rec, reader, m):
    return next(r["power_p05"] for r in pw["worlds"][world]["recipes"][rec]["readers"][reader] if r["n_mixed"] == m)


N: dict[str, str] = {}
# ---- positive controls (clean lab, 312 samples)
for k, name in (("qwen_Q1", "qwenQ1"), ("oss_Q1", "ossQ1"), ("qwen_Q2", "qwenQ2"), ("oss_Q2", "ossQ2"),
                ("probe", "probe")):
    for lvl, s in (("pooled", "pool"), ("within_problem", "prob"), ("within_case", "case")):
        N[f"pc-{name}-{s}"] = f(pc[k][lvl])
        N[f"pc-{name}-{s}-ci"] = ci(pc[k][f"{lvl}_ci"])
N["pc-nsamples"] = str(pc["qwen_Q1"]["n_samples"])
for m, s in (("Qwen/Qwen3.5-4B", "qwen"), ("Skywork/Skywork-OR1-Math-7B", "sky"),
             ("deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "ds")):
    N[f"probe-model-{s}"] = f(pr["primary"]["per_sample_auroc_by_model"][m])
# ---- reader tests
for ds in ("dev", "lab"):
    s = rt[(rt["dataset"] == ds) & rt["wpa"].notna()]
    N[f"ntests-{ds}"] = str(len(s))
    N[f"nominal-{ds}"] = str(int((s["wpa_p"] < 0.05).sum()))
N["ntests"] = str(int(N["ntests-dev"]) + int(N["ntests-lab"]))
N["minholm"] = f(rt["wpa_p_holm"].min())
for ds in ("dev", "lab"):
    for key in ("agree", "oss_S1", "oss_S2", "oss_V", "RA", "probe", "ansminp", "R3", "qwen_Q1", "oss_Q1", "oss_Q2"):
        r = R[(ds, key)]
        k = key.replace("_", "")
        N[f"wpa-{ds}-{k}"] = f(r.wpa)
        N[f"wpa-{ds}-{k}-ci"] = ci(r.wpa_ci)
        N[f"p-{ds}-{k}"] = f(r.wpa_p, 3)
        N[f"holm-{ds}-{k}"] = f(r.wpa_p_holm)
        N[f"raw-{ds}-{k}"] = f(r.wpa_raw)
N["train-auroc-ossV"] = f(R[("train", "oss_V")].auroc)
fz = jr["frozen_rules_lab"]
N["bal-j1-lab"], N["bal-v31-lab"], N["bal-true-lab"] = (f(fz["small_j1_V"]["bal_acc"]), f(fz["small_v3_1_RA"]["bal_acc"]),
                                                      f(fz["always_true"]["bal_acc"]))
nw = sum(1 for ds in md for k in md[ds] if md[ds][k]["xw"]["p"] < 0.05)
nt = sum(1 for ds in md for k in md[ds])
N["mundlak-nsig"], N["mundlak-n"], N["mundlak-exp"] = str(nw), str(nt), f(0.05 * nt, 1)
# ---- model-identity baseline, oracle spread
for ds in ("dev", "lab"):
    m = b["model_identity"][ds]
    N[f"modelid-{ds}"], N[f"modelid-{ds}-ci"], N[f"modelid-{ds}-p"] = f(m["wpa"]), ci(m["ci95"]), f(m["perm_p_one_sided"], 3)
    o = b["oracle_spread"][ds]
    N[f"oracle-{ds}"], N[f"oracle-{ds}-ci"] = f(o["mean"]), ci(o["ci95"])
# ---- label mechanics
cur = lm["curves"]
N["fs-lab"], N["fs-dev"] = f(max(cur["clean lab (16 / 10+10)"]["false_spurious"])), f(max(cur["dev split, byeolki (8 / 6x3)"]["false_spurious"]))
N["fs-10x3"], N["fs-10x5"] = f(max(cur["10 / 10 x 3 families"]["false_spurious"])), f(max(cur["10 / 10 x 5 families"]["false_spurious"]))
nl, nd = lm["lab"]["null"], lm["dev"]["null"]
N["null-exp-lab"], N["null-obs-lab"], N["null-p-lab"] = f(nl["expected_spurious_if_no_true_drop"], 1), str(nl["observed_spurious"]), f(nl["P_null_at_least_observed"])
N["null-exp-dev"], N["null-obs-dev"] = f(nd["expected_spurious_if_no_true_drop"], 1), str(nd["observed_spurious"])
N["null-share-dev"] = pct(nd["share_of_spurious_explained_by_null"])
N["eb-mass-lab"] = f(100 * lm["lab"]["eb"]["G_mass_ge_0.25"], 1) + r"\%"
N["eb-post-lab"], N["eb-post-dev"] = f(lm["lab"]["eb"]["observed_spurious_mean_p_true_spurious"]), f(lm["dev"]["eb"]["observed_spurious_mean_p_true_spurious"])
ls_ = b["lab"]
N["bonf-p"] = f(ls_["nonrobust_rows"][0]["null_pvalue"], 4)
N["bonf-alpha"] = f(ls_["bonferroni_alpha_all_rows"], 5)
N["bonf-next"] = f"{f(ls_['nonrobust_rows'][1]['null_pvalue'], 4)} and {f(ls_['nonrobust_rows'][2]['null_pvalue'], 4)}"
N["n-post-fragile"] = str(ls_["n_posterior_fragile_ge_0.8"])
N["exp-fragile"] = f(ls_["expected_truly_fragile_cases_lab_fit"], 1)
# ---- test-retest
N["rt-kappa"], N["rt-kappa-ci"] = f(rel["kappa"]), ci(rel["kappa_ci"])
N["rt-kappa-pred-ci"] = ci(rel["model_90pct_kappa"])
N["rt-agree"], N["rt-r"] = f(rel["agree_3class"]), f(rel["base_acc_test_retest_corr"])
N["rt-trunc"] = pct(rel["truncated_share"])
tr = b["truncation_retest"]
N["trunc-qwen"], N["trunc-ds"], N["trunc-sky"] = (pct(tr["capped_share_by_model"]["Qwen/Qwen3.5-4B"]),
                                                  pct(tr["capped_share_by_model"]["deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"]),
                                                  pct(tr["capped_share_by_model"]["Skywork/Skywork-OR1-Math-7B"]))
N["trunc-acc-fin"], N["trunc-acc-cap"] = f(tr["accuracy_finished"]), f(tr["accuracy_capped_forced_answer"])
# ---- reliability and power (power.json, 300 benchmarks per cell)
relab = pw["worlds"]["lab-fit"]["recipes"]["lab 16/10+10"]["reliability"]
N["phi"], N["auc-ceil"] = f(relab["phi_label_truth"]), f(relab["auroc_ceiling_across_cases"])
for m in (7, 20, 50, 100):
    N[f"pow-lab-perf-{m}"] = f(pw_at("lab-fit", "lab 16/10+10", "perfect detector", m))
    N[f"pow-lab-75-{m}"] = f(pw_at("lab-fit", "lab 16/10+10", "AUROC 0.75", m))
    N[f"pow-calc-perf-{m}"] = f(pw_at("lab-fit", "calculator 34/34+34", "perfect detector", m))
    N[f"pow-calc-75-{m}"] = f(pw_at("lab-fit", "calculator 34/34+34", "AUROC 0.75", m))
    N[f"pow-frag-perf-{m}"] = f(pw_at("fragile25", "lab 16/10+10", "perfect detector", m))
    N[f"pow-frag-75-{m}"] = f(pw_at("fragile25", "lab 16/10+10", "AUROC 0.75", m))
# ---- frontier
k2 = next(r for r in fr["lab-fit"] if r["samples"] == 6)
k4 = next(r for r in fr["lab-fit"] if r["samples"] == 12)
rec = next(r for r in fr["lab-fit"] if r["samples"] == 36)
rec15 = next(r for r in fr["fragile15"] if r["samples"] == 36)
N["fr-k2"], N["fr-k4"], N["fr-rec"], N["fr-rec15"] = f(k2["bal_acc_vs_label"]), f(k4["bal_acc_vs_label"]), f(rec["bal_acc_vs_label"]), f(rec15["bal_acc_vs_label"])
N["fr-k2-tok"] = f"{k2['tokens_at_4k'] / 1000:.1f}k"
N["fr-k4-tok"] = f"{k4['tokens_at_4k'] / 1000:.0f}k"
# ---- drift
v = b["drift"]["Codabench val"]
N["eta-val"], N["eta-chance"], N["eta-p"], N["eps-val"] = f(v["RA"]["eta2"]), f(v["chance_eta2"]), f(v["RA"]["perm_p"]), f(v["RA"]["epsilon2"])
N["eta-max-other"] = pct(max(dr[s]["eta2_model_RA"] for s in ("train (fit set)", "clean lab", "dev split")))
# ---- power sensitivity
if ps is not None:
    C = ps["cells"]
    q = ps["pi_bootstrap"]["pi_quantiles"]
    N["pi-q025"], N["pi-q50"], N["pi-q975"] = f(q["q025"], 3), f(q["q50"], 3), f(q["q975"], 3)
    for qn in ("q025", "q50", "q975"):
        key = next(k for k in C if k.startswith(f"D|pi_{qn}=") and k.endswith("|lab 16/10x2|perfect detector|20"))
        N[f"pow-boot-{qn}-20"] = f(C[key]["power_p05"])
        key = key.replace("|20", "|100")
        N[f"pow-boot-{qn}-100"] = f(C[key]["power_p05"])
    for rname, s in (("dev 8/6x3", "dev"), ("34/34x3", "calc3")):
        for m in (7, 20, 50, 100):
            N[f"pow-devfit-{s}-perf-{m}"] = f(C[f"C|dev-fit|{rname}|perfect detector|{m}"]["power_p05"])
            N[f"pow-devfit-{s}-75-{m}"] = f(C[f"C|dev-fit|{rname}|AUROC 0.75|{m}"]["power_p05"])

(TAB / "numbers.tex").write_text(
    "% generated by analysis/make_tables.py -- do not edit by hand\n"
    "\\makeatletter\n\\newcommand{\\nm}[1]{\\ifcsname num@#1\\endcsname\\csname num@#1\\endcsname"
    "\\else\\textbf{??#1??}\\fi}\n"
    + "".join(f"\\expandafter\\def\\csname num@{k}\\endcsname{{{v}}}\n" for k, v in N.items())
    + "\\makeatother\n", encoding="utf-8")

# ---- main table
MAIN = [("qwen_Q1", "Qwen3.5-4B judge, Q1 (correct?)"), ("oss_Q1", "gpt-oss-120b judge, Q1 (correct?)"),
        ("oss_Q2", "gpt-oss-120b judge, Q2 (survive?)"), ("oss_V", r"V, submitted (\texttt{small-j1})$^\dagger$"),
        ("probe", "Hidden-state probe"), ("RA", r"RA, submitted (\texttt{small-v3-1})"), ("agree", "Answer agreement")]


def beta(ds, key, which):
    x = md[ds].get(key)
    if x is None:
        return "--"
    e = x[which]
    star = "^{**}" if e["p"] < 0.01 else ("^{*}" if e["p"] < 0.05 else "")
    return f"${'+' if e['beta'] >= 0 else '-'}{f(abs(e['beta']))}{star}$ [{f(e['ci'][0])}, {f(e['ci'][1])}]"


rows = []
for key, name in MAIN:
    corr = f"{f(pc[key]['within_case'])} {ci(pc[key]['within_case_ci'])}" if key in pc else "--"
    rows.append(f"{name} & {corr} & {f(R[('lab', key)].wpa)} & {f(R[('dev', key)].wpa)} & "
                f"{beta('dev', key, 'xw')} & {beta('dev', key, 'xb')} \\\\")
mi = b["model_identity"]
rows.append(r"\midrule" + "\n" + f"Model-identity baseline (reference) & -- & {f(mi['lab']['wpa'])} & {f(mi['dev']['wpa'])} & -- & -- \\\\")
(TAB / "main_table.tex").write_text("\n".join(rows) + "\n\\bottomrule\n", encoding="utf-8")

# ---- appendix reader table
NAMES = {"agree": "answer agreement", "wait": "hesitation (wait/1k)", "ansminp": "min answer-token prob.",
         "tailconf": "tail confidence", "finished": "finished in cap", "t5": "premature commitment",
         "RA": "RA (submitted, small-v3-1)", "oss_V": "V (submitted, small-j1)", "probe": "linear probe",
         "noise_risk": "noise risk of acc.", "acc4k": "independent accuracy (K4)"}
FAMS = {"E1 trace scalars": "Trace signals", "Shipped reader (small-v3-1)": "Submitted (small-v3-1)",
        "Shipped reader (small-j1)": "Submitted (small-j1)"}
rows = []
for fam, g in rt[rt["dataset"] != "train"].groupby("family", sort=False):
    for reader, h in g.groupby("reader", sort=False):
        cells = []
        for d in ("dev", "lab"):
            x = h[h["dataset"] == d]
            if not len(x):
                cells += ["--"] * 4
                continue
            x = x.iloc[0]
            if pd.isna(x["wpa"]):
                cells += [f(x["auroc"]), "--", "--", "--"]
                continue
            cells += [f(x["auroc"]), f"{f(x['wpa'])} {ci(x['wpa_ci'])}", f(x["wpa_raw"]), f(x["wpa_p_holm"])]
        trr = rt[(rt["dataset"] == "train") & (rt["reader"] == reader)]
        cells.append(f(trr["auroc"].iloc[0]) if len(trr) else "--")
        name = NAMES.get(reader, reader.replace("_", r"\_")) + (r"$^\dagger$" if reader in SELECTED else "")
        rows.append(f"{FAMS.get(fam, fam).replace('&', r'\&')} & {name} & " + " & ".join(cells) + r" \\")
mrow = (r"\midrule" + "\nReference & model-identity baseline & -- & "
        f"{f(mi['dev']['wpa'])} {ci(mi['dev']['ci95'])} & {f(mi['dev']['wpa'])} & -- & -- & "
        f"{f(mi['lab']['wpa'])} {ci(mi['lab']['ci95'])} & {f(mi['lab']['wpa'])} & -- & -- \\\\")
tex = (r"""{\scriptsize
\setlength{\tabcolsep}{2.5pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{llccccccccc}
\toprule
 & & \multicolumn{4}{c}{dev (leaked, 20 mixed)} & \multicolumn{4}{c}{clean lab (7 mixed)} & train \\
family & reader & AUROC & WPA [95\%] & raw & Holm & AUROC & WPA [95\%] & raw & Holm & AUROC \\
\midrule
""" + "\n".join(rows) + "\n" + mrow + r"""
\bottomrule
\end{tabular}}}
""")
(TAB / "reader_table.tex").write_text(tex, encoding="utf-8")


# ---- power tables
def min_m(cells_prefix, reader):
    for m in (7, 20, 50, 100):
        if ps["cells"][f"{cells_prefix}|{reader}|{m}"]["power_p05"] >= 0.8:
            return str(m)
    return r"$>$100"


if ps is not None:
    order = ["dev 8/6x3", "10/10x3", "lab 16/10x2", "34/34x2", "34/34x3", "64/64x3", "34/34x5"]
    label = {"dev 8/6x3": r"8 / 6$\times$3 (dev)", "10/10x3": r"10 / 10$\times$3",
             "lab 16/10x2": r"16 / 10$\times$2 (our lab)", "34/34x2": r"34 / 34$\times$2 (calculator)",
             "34/34x3": r"34 / 34$\times$3", "64/64x3": r"64 / 64$\times$3", "34/34x5": r"34 / 34$\times$5"}
    rows = []
    for rname in order:
        c = []
        for wp in ("B|lab-fit", "B|fragile25", "C|dev-fit"):
            for rd in ("perfect detector", "AUROC 0.75"):
                key = f"{wp}|{rname}|{rd}|7"
                c.append(min_m(f"{wp}|{rname}", rd) if key in ps["cells"] else "")
        rows.append(f"{label[rname]} & " + " & ".join(c) + r" \\")
    (TAB / "power_table.tex").write_text("\n".join(rows) + "\n\\bottomrule\n", encoding="utf-8")

    rows = []
    for pi in (0.02, 0.044, 0.10, 0.15, 0.25, 0.40):
        c = []
        for rd, m in (("perfect detector", 20), ("AUROC 0.75", 50)):
            for rname in ("lab 16/10x2", "34/34x2"):
                for delta in (0.20, 0.30, 0.50):
                    c.append(f(ps["cells"][f"A|pi={pi}|delta={delta}|{rname}|{rd}|{m}"]["power_p05"]))
        rows.append(f"{pi:g} & " + " & ".join(c) + r" \\")
    (TAB / "sensitivity_table.tex").write_text("\n".join(rows) + "\n\\bottomrule\n", encoding="utf-8")

# ---- probe grid
rows = []
for mname, short in (("Qwen/Qwen3.5-4B", "Qwen3.5-4B"), ("Skywork/Skywork-OR1-Math-7B", "Skywork-OR1-7B"),
                     ("deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "DeepSeek-R1-8B")):
    c = [f(pr["grid"][f"{mname}|pos{p}|d{d}"]) for p in (0, 1024, 2048, 4096) for d in ("0.25", "0.50", "0.75")]
    rows.append(f"{short} & " + " & ".join(c) + r" \\")
(TAB / "probe_grid_table.tex").write_text("\n".join(rows) + "\n\\bottomrule\n", encoding="utf-8")
print(f"{len(N)} numbers; tables written to {TAB}; power sensitivity {'included' if ps else 'MISSING'}")
