"""Identifiability of within-problem robustness prediction under accuracy-drop labels. **Agent: Siddhant's agent**
(2026-11-03). CPU only, numpy/scipy, seed 1234. Writes writeup/out/power.json.

Generative model (one benchmark):
  - each problem has 3 models; each case draws an accuracy p from the clean lab's empirical case accuracies
    (pooled over its 36 samples) and a TRUE class: fragile with probability pi (one random family drops by delta,
    the other by 0), else robust (no drop);
  - observed labels come from a sampling recipe (n0 originals, nf per family, 2 families; robust <= 0.10,
    non-robust >= 0.25, else unlabelled), exactly as in the lab;
  - a reader's score is  s = d * 1[truly robust] + N(0, 1), so its AUROC against the TRUE class is
    Phi(d / sqrt 2); d = inf is a perfect robustness detector (ties broken at random within a class).
  - problems are generated until `n_mixed` of them are mixed in the OBSERVED labels (>= 1 robust and >= 1
    non-robust labelled case); the reader is scored by within-problem pairwise accuracy (WPA) against the
    observed labels, one-sided within-problem label-permutation test at alpha 0.05 (500 permutations).
Worlds:
  lab-fit   : pi and delta from the lab's empirical-Bayes fit (2.2% of family drops at 0.50 -> pi 0.044, delta 0.5)
  fragile25 : pi 0.25, delta 0.30 (a population where fragility is common)
Recipes: lab (16 / 10 + 10) and the calculator's <=5% recipe for 2 families (34 / 34 + 34).
Also reports the expected WPA and the across-case AUROC that each reader reaches against the observed labels
(the attenuation the label noise imposes), and the label's reliability (phi coefficient of the observed label
with the true class, among labelled cases) in each world.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

WU = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
OUT = paths.OUT
RNG = np.random.default_rng(1234)
LO, HI = 0.10, 0.25
WORLDS = {"lab-fit": (0.044, 0.50), "fragile25": (0.25, 0.30)}
RECIPES = {"lab 16/10+10": (16, 10), "calculator 34/34+34": (34, 34)}
DS = {"AUROC 0.65": norm.ppf(0.65) * np.sqrt(2), "AUROC 0.75": norm.ppf(0.75) * np.sqrt(2),
      "AUROC 0.85": norm.ppf(0.85) * np.sqrt(2), "perfect detector": np.inf}
NMIX = (7, 20, 50, 100, 200)
NSIM, NPERM = 300, 500


def case_ps() -> np.ndarray:
    lab = pd.read_csv(OUT / "lab_rows_mechanics.csv")
    return ((lab["c0"] + lab["cd"] + lab["cr"]) / 36.0).to_numpy()


P_EMP = case_ps()


def gen_cases(n_cases: int, pi: float, delta: float, n0: int, nf: int):
    p = RNG.choice(P_EMP, n_cases)
    frag = RNG.random(n_cases) < pi
    fam = RNG.integers(0, 2, n_cases)
    d1 = np.where(frag & (fam == 0), delta, 0.0)
    d2 = np.where(frag & (fam == 1), delta, 0.0)
    c0 = RNG.binomial(n0, p)
    c1 = RNG.binomial(nf, np.clip(p - d1, 0, 1))
    c2 = RNG.binomial(nf, np.clip(p - d2, 0, 1))
    md = np.maximum(c0 / n0 - c1 / nf, c0 / n0 - c2 / nf)
    lab = np.where(md <= LO + 1e-9, 1, np.where(md >= HI - 1e-9, 0, -1))  # 1 robust, 0 non-robust, -1 unlabelled
    return (~frag).astype(int), lab


def collect(n_mixed: int, pi: float, delta: float, n0: int, nf: int):
    """Generate problems (3 cases each) until n_mixed observed-mixed problems; returns list of (true, label)."""
    out, batch = [], max(200, int(4 * n_mixed / max(pi, 0.02)))
    while len(out) < n_mixed:
        t, l = gen_cases(3 * batch, pi, delta, n0, nf)
        t, l = t.reshape(batch, 3), l.reshape(batch, 3)
        for i in range(batch):
            m = l[i] >= 0
            if (l[i] == 1).any() and (l[i] == 0).any():
                out.append((t[i][m], l[i][m]))
                if len(out) == n_mixed:
                    break
    return out


def score(true: np.ndarray, d: float) -> np.ndarray:
    if np.isinf(d):
        return true + 1e-6 * RNG.random(len(true))
    return d * true + RNG.standard_normal(len(true))


def wpa_and_p(groups, d: float):
    blocks, stat = [], []
    for t, y in groups:
        s = score(t, d)
        r, n = s[y == 1], s[y == 0]
        stat.append(((r[:, None] > n[None, :]) + 0.5 * (r[:, None] == n[None, :])).mean())
        blocks.append((rankdata(s), int(y.sum()), len(y)))
    obs = float(np.mean(stat))
    tot = np.zeros(NPERM)
    for ranks, k, n in blocks:
        chosen = np.argsort(RNG.random((NPERM, n)), axis=1)[:, :k]
        tot += (ranks[chosen].sum(1) - k * (k + 1) / 2) / (k * (n - k))
    pval = ((tot / len(blocks) >= obs - 1e-12).sum() + 1) / (NPERM + 1)
    return obs, pval


def reliability(pi: float, delta: float, n0: int, nf: int, n: int = 200000) -> dict:
    t, l = gen_cases(n, pi, delta, n0, nf)
    m = l >= 0
    t, l = t[m], l[m]
    phi = float(np.corrcoef(t, l)[0, 1])
    # AUROC a perfect detector reaches against observed labels (across cases): P(score(robust-labelled) > ...)
    pos, neg = t[l == 1].mean(), t[l == 0].mean()
    auc_perfect = pos * (1 - neg) + 0.5 * (pos * neg + (1 - pos) * (1 - neg))
    return {"labelled_share": round(float(m.mean()), 3), "phi_label_truth": round(phi, 3),
            "P_truly_robust_given_robust_label": round(float(pos), 3),
            "P_truly_robust_given_nonrobust_label": round(float(neg), 3),
            "auroc_ceiling_across_cases": round(float(auc_perfect), 3)}


def main() -> int:
    res = {"design": __doc__.split("\n\n")[1], "worlds": {}}
    for wname, (pi, delta) in WORLDS.items():
        res["worlds"][wname] = {"pi": pi, "delta": delta, "recipes": {}}
        for rname, (n0, nf) in RECIPES.items():
            rec = {"reliability": reliability(pi, delta, n0, nf), "readers": {}}
            for dname, d in DS.items():
                rows = []
                for nm in NMIX:
                    w, ps = [], []
                    for _ in range(NSIM if nm <= 100 else NSIM // 2):
                        g = collect(nm, pi, delta, n0, nf)
                        a, p = wpa_and_p(g, d)
                        w.append(a); ps.append(p)
                    rows.append({"n_mixed": nm, "mean_wpa": round(float(np.mean(w)), 3),
                                 "power_p05": round(float(np.mean(np.array(ps) < 0.05)), 3)})
                rec["readers"][dname] = rows
                print(wname, rname, dname, [(r["n_mixed"], r["mean_wpa"], r["power_p05"]) for r in rows], flush=True)
            res["worlds"][wname]["recipes"][rname] = rec
            print(wname, rname, "reliability", rec["reliability"], flush=True)
    (OUT / "power.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
