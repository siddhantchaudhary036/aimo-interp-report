"""WP1: label mechanics on our clean lab, the development split and the train-main-v2 recipe.
**Agent: Siddhant's agent** (2026-11-03). CPU only, deterministic (seed 1234). Writes writeup/out/label_mechanics.json.

Datasets
- clean lab (Meghna, non-leaked): 26 problems x 3 models, n0 = 16 originals, distractor 10, rephrase 10, cap 8,192.
- dev split (leaked, development-only: statistics that compare indicators / describe labels, nothing fitted ships):
  byeolki's recipe, n0 = 8, rename / typos / distract 6 each. Rows with base 0 have no variant samples.
- train-main-v2 (organizers): max_drop only; we ask which (n0, nv) lattices can produce the observed values.
"""
from __future__ import annotations

import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WU = HERE.parent
WORK = WU.parent
REPO = WORK.parent
sys.path.insert(0, str(WU / "robustlabel"))
import labelmech as lm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
OUT = paths.OUT
LAB = paths.LAB_LABELS
DEV = paths.DEV_SPLIT
TRAIN = paths.TRAIN_MAX_DROP
LO, HI = 0.10, 0.25


def lab_counts() -> pd.DataFrame:
    d = pd.read_csv(LAB)
    d["c0"] = (d["base_acc"] * 16).round().astype(int)
    d["cd"] = (d["acc_distractor"] * 10).round().astype(int)
    d["cr"] = (d["acc_rephrase"] * 10).round().astype(int)
    assert np.allclose(d["c0"] / 16, d["base_acc"], atol=1e-6) and np.allclose(d["cd"] / 10, d["acc_distractor"], atol=1e-6)
    return d


def dev_counts() -> pd.DataFrame:
    if not DEV.exists():  # released archive: per-condition counts only (no leaked problem texts)
        d = pd.read_csv(paths.need(paths.DEV_COUNTS, "dev per-condition counts"))
        return d[~d["base_zero"].astype(bool)].copy()
    d = pd.read_csv(DEV)
    d = d[~d["base_zero"]].copy()
    d["c0"] = (d["base_acc"] * 8).round().astype(int)
    for f in ("rename", "typos", "distract"):
        d[f"c_{f}"] = (d[f"acc_{f}"] * 6).round().astype(int)
    return d


def mixed_problems(d: pd.DataFrame, pid="problem_id") -> list:
    g = d[d["label"].isin(["robust", "spurious"])].groupby(pid)["label"].nunique()
    return sorted(g[g == 2].index)


def null_block(rows, n0, nf, labels) -> dict:
    """Exact conditional null per row + expected number of spurious labels if no case had any true drop."""
    res = [lm.conditional_null(r, n0, nf, LO, HI) for r in rows]
    ps = np.array([x["p_spurious_null"] for x in res])
    pv = np.array([x["pvalue"] for x in res])
    lab = np.asarray(labels)
    n_sp = int((lab == "spurious").sum())
    dist = lm.poisson_binomial(ps)
    exp = float(ps.sum())
    sp_p = pv[lab == "spurious"]
    return {
        "n_rows": len(rows), "observed_spurious": n_sp,
        "expected_spurious_if_no_true_drop": round(exp, 2),
        "share_of_spurious_explained_by_null": round(exp / n_sp, 3) if n_sp else None,
        "P_null_at_least_observed": round(float(dist[n_sp:].sum()), 4),
        "spurious_rows_exact_pvalues": [round(float(x), 4) for x in sorted(sp_p)],
        "spurious_rows_p_lt_0.05": int((sp_p < 0.05).sum()),
        "storey_pi0_all_rows": round(lm.storey_pi0(pv), 3),
        "per_row": res,
    }


def eb_block(rows, n0, nf, labels, iters=300) -> dict:
    fit = lm.eb_fit(rows, n0, nf, iters=iters, lo=LO, hi=HI)
    post = fit["posterior"]
    lab = np.asarray(labels)
    pr = np.array([p["p_true_robust"] for p in post])
    ps = np.array([p["p_true_spurious"] for p in post])
    out = {"G": {f"{d:+.2f}": round(float(g), 4) for d, g in zip(fit["grid"], fit["G"]) if g > 1e-3},
           "G_mass_le_0.10": round(float(fit["G"][fit["grid"] <= LO + 1e-9].sum()), 3),
           "G_mass_ge_0.25": round(float(fit["G"][fit["grid"] >= HI - 1e-9].sum()), 3)}
    for name in ("robust", "spurious"):
        m = lab == name
        if m.any():
            out[f"observed_{name}_n"] = int(m.sum())
            out[f"observed_{name}_mean_p_true_robust"] = round(float(pr[m].mean()), 3)
            out[f"observed_{name}_mean_p_true_spurious"] = round(float(ps[m].mean()), 3)
    labelled = lab != "unlabeled"
    correct = np.where(lab == "robust", pr, np.where(lab == "spurious", ps, np.nan))
    out["expected_label_accuracy_vs_truth_labelled"] = round(float(np.nanmean(correct[labelled])), 3)
    out["posterior"] = post
    return out


def oracle_ceiling(d: pd.DataFrame, pid: str = "problem_id") -> dict:
    """Expected within-problem pairwise accuracy (against the OBSERVED labels) of an oracle that knows each case's
    TRUE class (robust 1 / unlabeled 0.5 / spurious 0), under the empirical-Bayes posterior. Ties count 0.5."""
    lab = d[d["label"].isin(["robust", "spurious"])].copy()
    lab["pR"], lab["pS"] = lab["eb_p_true_robust"], lab["eb_p_true_spurious"]
    lab["pU"] = (1 - lab["pR"] - lab["pS"]).clip(lower=0)
    per = []
    for _, g in lab.groupby(pid):
        r, s = g[g["label"] == "robust"], g[g["label"] == "spurious"]
        if r.empty or s.empty:
            continue
        vals = []
        for a in r.itertuples():
            for b in s.itertuples():
                pa = {1.0: a.pR, 0.5: a.pU, 0.0: a.pS}
                pb = {1.0: b.pR, 0.5: b.pU, 0.0: b.pS}
                e = sum(pa[x] * pb[y] * (1.0 if x > y else 0.5 if x == y else 0.0) for x in pa for y in pb)
                vals.append(e)
        per.append(float(np.mean(vals)))
    return {"n_mixed": len(per), "oracle_expected_wpa": round(float(np.mean(per)), 3) if per else None,
            "per_problem": [round(x, 3) for x in per]}


def recipe_lattice(values) -> dict:
    """Which (n0, nv) can write every observed max_drop as a/n0 - b/nv (0<=a<=n0, 0<=b<=nv), to 1e-6 after the
    card's 2-decimal rounding (|err| <= 0.005)."""
    vals = sorted(set(float(v) for v in values))
    ok = []
    v = np.asarray(vals)[:, None]
    for n0 in range(4, 101):
        a = np.arange(n0 + 1)[None, :] / n0
        for nv in range(4, 201):
            b = np.clip(np.round(nv * (a - v)), 0, nv)          # best b for each (value, a)
            err = np.abs(a - b / nv - v).min(axis=1)
            if (err <= 0.005 + 1e-9).all():
                ok.append((n0, nv))
    small = sorted(ok, key=lambda t: (t[0] + t[1], t))[:12]
    plain = [(n0, nv) for n0, nv in ok if n0 == nv]
    return {"observed_values": vals, "n_consistent": len(ok), "smallest_consistent": small,
            "consistent_equal_n": plain[:10], "plain_10_vs_10_consistent": (10, 10) in ok,
            "note": "two-decimal rounding on the card allows +/-0.005"}


def curves() -> dict:
    """Figure 1: P(labelled spurious | p, no true drop) and P(labelled robust | p, one family drops 0.30)."""
    ps = np.round(np.linspace(0.05, 0.95, 19), 3)
    recipes = {
        "clean lab (16 / 10+10)": (16, [10, 10]),
        "dev split, byeolki (8 / 6x3)": (8, [6, 6, 6]),
        "10 / 10 x 3 families": (10, [10, 10, 10]),
        "10 / 10 x 5 families": (10, [10, 10, 10, 10, 10]),
        "32 / 32 x 3 families": (32, [32, 32, 32]),
    }
    out = {}
    for name, (n0, nf) in recipes.items():
        F = len(nf)
        fs = [lm.label_probs(p, [0.0] * F, n0, nf, LO, HI)["spurious"] for p in ps]
        fr = [lm.label_probs(p, [0.30] + [0.0] * (F - 1), n0, nf, LO, HI)["robust"] if p >= 0.35 else None
              for p in ps]
        ul = [lm.label_probs(p, [0.0] * F, n0, nf, LO, HI)["unlabeled"] for p in ps]
        out[name] = {"p": ps.tolist(), "false_spurious": [round(x, 4) for x in fs],
                     "unlabeled_if_robust": [round(x, 4) for x in ul],
                     "robust_if_fragile_0.30": [None if x is None else round(x, 4) for x in fr]}
    return out


def calculator() -> dict:
    rows = []
    for F in (2, 3, 5):
        for n0, nf in ((8, 6), (10, 10), (16, 10), (20, 20), (32, 32), (50, 50), (64, 64)):
            r = lm.recipe_error(n0, nf, F)
            rows.append({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    best = {}
    for F in (2, 3, 5):
        for tgt in (0.10, 0.05):
            b = lm.cheapest_recipe(tgt, F=F)
            best[f"F{F}_target{tgt}"] = None if b is None else {k: (round(v, 4) if isinstance(v, float) else v)
                                                                for k, v in b.items()}
    return {"table": rows, "cheapest": best,
            "definition": "max over p in [0.2, 0.95] of P(spurious | no true drop) and P(robust | one family drops 0.30)"}


def by_p_bin(d: pd.DataFrame, n0col: str, n0: int) -> list:
    """Observed spurious share by base-accuracy bin (labelled rows)."""
    lab = d[d["label"].isin(["robust", "spurious"])]
    bins = [(-0.01, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 0.95), (0.95, 1.01)]
    out = []
    for a, b in bins:
        m = (lab[n0col] / n0 > a) & (lab[n0col] / n0 <= b)
        if m.any():
            out.append({"bin": [a, b], "n": int(m.sum()), "spurious_share": round(float((lab.loc[m, "label"] == "spurious").mean()), 3)})
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"created": pd.Timestamp.now().isoformat(timespec="seconds"), "lo": LO, "hi": HI}

    lab = lab_counts()
    rows = lab[["c0", "cd", "cr"]].to_numpy().tolist()
    res["lab"] = {
        "n": len(lab), "label_counts": lab["label"].value_counts().to_dict(),
        "mixed_problems": mixed_problems(lab),
        "null": null_block(rows, 16, [10, 10], lab["label"]),
        "split_half": lm.split_half(rows, 16, [10, 10], n_splits=2000, seed=1234),
        "spurious_by_base_bin": by_p_bin(lab, "c0", 16),
    }
    eb = eb_block(rows, 16, [10, 10], lab["label"])
    lab["eb_p_true_robust"] = [p["p_true_robust"] for p in eb["posterior"]]
    lab["eb_p_true_spurious"] = [p["p_true_spurious"] for p in eb["posterior"]]
    lab["null_p_spurious"] = [x["p_spurious_null"] for x in res["lab"]["null"]["per_row"]]
    lab["null_pvalue"] = [x["pvalue"] for x in res["lab"]["null"]["per_row"]]
    res["lab"]["eb"] = {k: v for k, v in eb.items() if k != "posterior"}
    mp = res["lab"]["mixed_problems"]
    mix = lab[lab["problem_id"].isin(mp)]
    res["lab"]["mixed_rows"] = mix[["problem_id", "model", "base_acc", "acc_distractor", "acc_rephrase", "max_drop",
                                    "label", "null_pvalue", "eb_p_true_spurious"]].round(4).to_dict("records")
    res["lab"]["oracle_ceiling"] = oracle_ceiling(lab)
    lab.to_csv(OUT / "lab_rows_mechanics.csv", index=False, lineterminator="\n")

    dev = dev_counts()
    drow = dev[["c0", "c_rename", "c_typos", "c_distract"]].to_numpy().tolist()
    res["dev"] = {
        "n": len(dev), "label_counts": dev["label"].value_counts().to_dict(),
        "mixed_problems_n": len(mixed_problems(dev)),
        "null": {k: v for k, v in null_block(drow, 8, [6, 6, 6], dev["label"]).items() if k != "per_row"},
        "split_half": lm.split_half(drow, 8, [6, 6, 6], n_splits=2000, seed=1234),
        "spurious_by_base_bin": by_p_bin(dev, "c0", 8),
        "note": "leaked development split: descriptive statistics of the labels only",
    }
    deb = eb_block(drow, 8, [6, 6, 6], dev["label"], iters=200)
    res["dev"]["eb"] = {k: v for k, v in deb.items() if k != "posterior"}
    dev["null_p_spurious"] = [lm.conditional_null(r, 8, [6, 6, 6], LO, HI)["p_spurious_null"] for r in drow]
    dev["eb_p_true_spurious"] = [p["p_true_spurious"] for p in deb["posterior"]]
    dev["eb_p_true_robust"] = [p["p_true_robust"] for p in deb["posterior"]]
    res["dev"]["oracle_ceiling"] = oracle_ceiling(dev)
    dev.to_csv(OUT / "dev_rows_mechanics.csv", index=False, lineterminator="\n")

    if TRAIN.suffix == ".csv":
        vals = pd.read_csv(TRAIN)["max_drop"].dropna().astype(float).tolist()
    else:
        tr = [json.loads(l) for l in TRAIN.read_text(encoding="utf-8").splitlines() if l.strip()]
        vals = [float(r["max_drop"]) for r in tr if r.get("max_drop") not in (None, "", "None")]
    res["train_recipe_lattice"] = recipe_lattice(vals)
    res["curves"] = curves()
    res["calculator"] = calculator()
    (OUT / "label_mechanics.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")

    s = res["lab"]
    print("LAB null:", {k: v for k, v in s["null"].items() if k != "per_row"})
    print("LAB split-half:", s["split_half"])
    print("LAB EB:", s["eb"])
    print("LAB spurious by bin:", s["spurious_by_base_bin"])
    print("DEV null:", res["dev"]["null"])
    print("DEV split-half:", res["dev"]["split_half"])
    print("DEV EB:", res["dev"]["eb"])
    print("DEV by bin:", res["dev"]["spurious_by_base_bin"])
    print("TRAIN lattice:", res["train_recipe_lattice"])
    print("CALC cheapest:", res["calculator"]["cheapest"])
    print("CEILING lab:", res["lab"]["oracle_ceiling"], "dev:", {k: v for k, v in res["dev"]["oracle_ceiling"].items()
                                                                 if k != "per_problem"})
    for k, v in res["curves"].items():
        rf = [x for x in v["robust_if_fragile_0.30"] if x is not None]
        print(k, "max false-spurious", max(v["false_spurious"]), "at p", v["p"][int(np.argmax(v["false_spurious"]))],
              "| robust-if-fragile range", round(min(rf), 3), round(max(rf), 3))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
