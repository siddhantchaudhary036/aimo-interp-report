"""Compute-accuracy frontier of a direct test-time counterfactual check. **Agent: Siddhant's agent** (2026-11-03).

A checker re-samples the model k0 times on the original and k times on each of F perturbations (same families as the
label, which is an upper bound: at test time the families are unknown) and calls 'spurious' when its max_drop >= t
(t = 0.175, the midpoint of the label band). Everything is exact (binomial lattices) given a population of cases:

  world 'lab-fit'   : p from the clean lab's empirical-Bayes posterior means (78 cases), per-family drop prior G
                      fitted on the lab (label_mechanics.py)
  world 'fragile15' : same p, but 15% of cases have a true drop of 0.30 on one family (a more fragile population)

The label itself uses the lab recipe (16 / 10 + 10). Reported per (world, k): balanced accuracy of the checker
against the OBSERVED label, against the TRUE class, and the decode cost in tokens at the label cap (8,192) and at a
bundle-sized cap (4,096). Writes writeup/out/frontier.json.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WU = HERE.parent
sys.path.insert(0, str(WU / "robustlabel"))
import labelmech as lm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
OUT = paths.OUT
LO, HI, T = 0.10, 0.25, 0.175
LABEL = (16, [10, 10])


def population(world: str):
    lab = pd.read_csv(OUT / "lab_rows_mechanics.csv")
    lmj = json.loads((OUT / "label_mechanics.json").read_text(encoding="utf-8"))
    ps = []
    # posterior mean p per row is not stored; use the pooled accuracy over all 36 samples (H0 MLE) as the case's p
    for r in lab.itertuples():
        ps.append((r.c0 + r.cd + r.cr) / 36.0)
    if world == "lab-fit":
        G = {float(k): v for k, v in lmj["lab"]["eb"]["G"].items()}
        cases = []
        for p in ps:
            for (d1, w1), (d2, w2) in itertools.product(G.items(), G.items()):
                cases.append((p, [d1, d2], w1 * w2))
    else:
        cases = []
        for p in ps:
            cases += [(p, [0.0, 0.0], 0.85), (p, [0.30, 0.0], 0.15)]
    return cases


def evaluate(cases, k0: int, k: int) -> dict:
    tp = fn = tn = fp = 0.0      # vs observed label
    ttp = tfn = ttn = tfp = 0.0  # vs true class
    for p, d, w in cases:
        lab = lm.label_probs(p, d, LABEL[0], LABEL[1], LO, HI)
        chk = lm.label_probs(p, d, k0, [k, k], T - 1e-6, T)
        cs = chk["spurious"]
        tp += w * lab["spurious"] * cs; fn += w * lab["spurious"] * (1 - cs)
        tn += w * lab["robust"] * (1 - cs); fp += w * lab["robust"] * cs
        truth = lm.true_label(d, LO, HI)
        if truth == "spurious":
            ttp += w * cs; tfn += w * (1 - cs)
        elif truth == "robust":
            ttn += w * (1 - cs); tfp += w * cs
    bal = 0.5 * (tp / (tp + fn) + tn / (tn + fp)) if (tp + fn) > 0 and (tn + fp) > 0 else None
    tbal = 0.5 * (ttp / (ttp + tfn) + ttn / (ttn + tfp)) if (ttp + tfn) > 0 and (ttn + tfp) > 0 else None
    return {"k0": k0, "k": k, "samples": k0 + 2 * k, "bal_acc_vs_label": None if bal is None else round(bal, 3),
            "bal_acc_vs_truth": None if tbal is None else round(tbal, 3),
            "tokens_at_8k": (k0 + 2 * k) * 8192, "tokens_at_4k": (k0 + 2 * k) * 4096}


def retest_prediction(world: str, only_rows=None) -> dict:
    """Predicted agreement between two independent runs of the label recipe (same cases), aggregated over the
    world's cases: 3-class agreement and kappa, and the share of first-run spurious labels that repeat."""
    lab = pd.read_csv(OUT / "lab_rows_mechanics.csv")
    keep = np.ones(len(lab), bool) if only_rows is None else lab["problem_id"].isin(only_rows).to_numpy()
    cases = [c for i, c in enumerate(population(world)) if keep[i // (len(population(world)) // len(lab))]]
    P = np.zeros((3, 3))
    for p, d, w in cases:
        lp = lm.label_probs(p, d, LABEL[0], LABEL[1], LO, HI)
        v = np.array([lp["robust"], lp["spurious"], lp["unlabeled"]])
        P += w * np.outer(v, v)
    P /= P.sum()
    po, pe = float(np.trace(P)), float((P.sum(0) * P.sum(1)).sum())
    return {"agree_3class": round(po, 3), "kappa_3class": round((po - pe) / (1 - pe), 3),
            "spurious_repeats": round(float(P[1, 1] / P[1].sum()), 3),
            "robust_repeats": round(float(P[0, 0] / P[0].sum()), 3)}


def main() -> int:
    res = {}
    mixed = json.loads((OUT / "label_mechanics.json").read_text(encoding="utf-8"))["lab"]["mixed_problems"]
    for world in ("lab-fit", "fragile15"):
        cases = population(world)
        res[world] = [evaluate(cases, k0, k) for k0, k in ((2, 2), (4, 4), (8, 8), (16, 10), (16, 16), (32, 32),
                                                          (64, 64))]
        res[f"retest_{world}_all78"] = retest_prediction(world)
        res[f"retest_{world}_mixed21"] = retest_prediction(world, mixed)
    (OUT / "frontier.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for w, rows in res.items():
        print(w)
        for r in (rows if isinstance(rows, list) else [rows]):
            print("  ", r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
