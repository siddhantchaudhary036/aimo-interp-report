"""Sensitivity of the power analysis (revision for the conditional accept, 2026-11-26). CPU only, deterministic.
Writes out/power_sensitivity.json (and out/pi_bootstrap.json).

Same generative model, reader model and within-problem permutation test as power.py, generalised to F families and to
per-family drops drawn from an empirical-Bayes mixture. Problems have 3 cases (3 models); a benchmark is generated until
m problems are mixed in the OBSERVED labels; readers are scored by WPA against the observed labels; one-sided
within-problem label-permutation test at alpha 0.05.

Parts
  A  fragility grid: pi in {0.02, 0.044, 0.10, 0.15, 0.25, 0.40} x drop size delta in {0.20, 0.30, 0.50}; lab
     accuracies; recipes lab 16/10x2 and calculator 34/34x2.
  B  recipe grid: worlds lab-fit (pi 0.044, delta 0.5) and fragile25 (pi 0.25, delta 0.3); recipes dev 8/6x3,
     10/10x3, lab 16/10x2, 34/34x2, 34/34x3, 64/64x3, 34/34x5 (one random family drops when a case is fragile).
  C  dev-fit world: case accuracies from the dev split, per-family drops i.i.d. from the dev empirical-Bayes prior G
     (3 families, a real mixture of drop sizes); recipes dev 8/6x3 and 34/34x3.
  D  uncertainty in pi: problem-level bootstrap (B = 200) of the lab empirical-Bayes fit; pi = 2 x G-mass at >= 0.25
     (the convention behind the lab-fit 0.044); power at the 2.5 / 50 / 97.5% quantiles of pi, delta 0.5.
Readers: perfect detector and true AUROC 0.75. m in {7, 20, 50, 100}. 200 benchmarks per cell, 300 permutations.

    python analysis/power_sensitivity.py            # full run, about 1 h on 8 cores
    python analysis/power_sensitivity.py --quick    # 20 benchmarks per cell, smoke test
"""
from __future__ import annotations

import hashlib
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402

sys.path.insert(0, str(paths.ROBUSTLABEL))
import labelmech as lm  # noqa: E402

LO, HI = 0.10, 0.25
READERS = {"perfect detector": np.inf, "AUROC 0.75": norm.ppf(0.75) * np.sqrt(2)}
NMIX = (7, 20, 50, 100)
QUICK = "--quick" in sys.argv
NSIM, NPERM = (20, 100) if QUICK else (200, 300)
RECIPES = {"dev 8/6x3": (8, 6, 3), "10/10x3": (10, 10, 3), "lab 16/10x2": (16, 10, 2), "34/34x2": (34, 34, 2),
           "34/34x3": (34, 34, 3), "64/64x3": (64, 64, 3), "34/34x5": (34, 34, 5)}


def lab_ps() -> np.ndarray:
    lab = pd.read_csv(paths.OUT / "lab_rows_mechanics.csv")
    return ((lab["c0"] + lab["cd"] + lab["cr"]) / 36.0).to_numpy()


def dev_ps() -> np.ndarray:
    d = pd.read_csv(paths.DEV_COUNTS)
    return ((d["c0"] + d["c_rename"] + d["c_typos"] + d["c_distract"]) / 26.0).to_numpy()


def dev_G() -> tuple[np.ndarray, np.ndarray]:
    g = json.loads((paths.OUT / "label_mechanics.json").read_text(encoding="utf-8"))["dev"]["eb"]["G"]
    grid = np.array([float(k) for k in g]); w = np.array(list(g.values()), dtype=float)
    return grid, w / w.sum()


def gen_cases(rng, n, world, recipe, P):
    """Returns (true robust 0/1, observed label 1 robust / 0 non-robust / -1 unlabelled)."""
    n0, nf, F = recipe
    p = rng.choice(P, n)
    if world["kind"] == "single":
        frag = rng.random(n) < world["pi"]
        fam = rng.integers(0, F, n)
        drops = np.zeros((n, F))
        drops[np.arange(n), fam] = np.where(frag, world["delta"], 0.0)
    else:  # i.i.d. per-family drops from a mixture G
        drops = rng.choice(world["grid"], size=(n, F), p=world["w"])
    true = (drops.max(1) <= LO + 1e-9).astype(int)
    c0 = rng.binomial(n0, p)
    cf = rng.binomial(nf, np.clip(p[:, None] - drops, 0, 1))
    md = (c0 / n0)[:, None] - cf / nf
    md = md.max(1)
    lab = np.where(md <= LO + 1e-9, 1, np.where(md >= HI - 1e-9, 0, -1))
    return true, lab


def collect(rng, m, world, recipe, P):
    out = []
    while len(out) < m:
        t, l = gen_cases(rng, 3 * 400, world, recipe, P)
        t, l = t.reshape(400, 3), l.reshape(400, 3)
        for i in range(400):
            if (l[i] == 1).any() and (l[i] == 0).any():
                k = l[i] >= 0
                out.append((t[i][k], l[i][k]))
                if len(out) == m:
                    break
    return out


def wpa_and_p(rng, groups, d):
    stat, blocks = [], []
    for t, y in groups:
        s = t + 1e-6 * rng.random(len(t)) if np.isinf(d) else d * t + rng.standard_normal(len(t))
        r, n = s[y == 1], s[y == 0]
        stat.append(((r[:, None] > n[None, :]) + 0.5 * (r[:, None] == n[None, :])).mean())
        blocks.append((rankdata(s), int(y.sum()), len(y)))
    obs = float(np.mean(stat))
    tot = np.zeros(NPERM)
    for ranks, k, n in blocks:
        chosen = np.argsort(rng.random((NPERM, n)), axis=1)[:, :k]
        tot += (ranks[chosen].sum(1) - k * (k + 1) / 2) / (k * (n - k))
    return obs, ((tot / len(blocks) >= obs - 1e-12).sum() + 1) / (NPERM + 1)


def run_cell(cell):
    key, world, recipe, acc, reader, m = cell
    seed = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    P = DEV_P if acc == "dev" else LAB_P
    w, ps = [], []
    for _ in range(NSIM):
        a, p = wpa_and_p(rng, collect(rng, m, world, recipe, P), READERS[reader])
        w.append(a); ps.append(p)
    return key, {"mean_wpa": round(float(np.mean(w)), 3), "power_p05": round(float(np.mean(np.array(ps) < 0.05)), 3)}


def boot_one(b):
    rng = np.random.default_rng(10_000 + b)
    lab = pd.read_csv(paths.OUT / "lab_rows_mechanics.csv")
    probs = lab["problem_id"].unique()
    pick = rng.choice(probs, len(probs), replace=True)
    rows = pd.concat([lab[lab["problem_id"] == q] for q in pick])[["c0", "cd", "cr"]].to_numpy().tolist()
    fit = lm.eb_fit(rows, 16, [10, 10], iters=300, lo=LO, hi=HI)
    return float(fit["G"][fit["grid"] >= HI - 1e-9].sum())


LAB_P = lab_ps()
DEV_P = dev_ps() if paths.DEV_COUNTS.exists() else None


def cells_for(prefix, world, recipes, acc):
    out = []
    for rname in recipes:
        for reader in READERS:
            for m in NMIX:
                out.append((f"{prefix}|{rname}|{reader}|{m}", world, RECIPES[rname], acc, reader, m))
    return out


def main() -> int:
    res = {"design": __doc__.split("\n\n")[1] + "\n\n" + __doc__.split("\n\n")[2], "quick": QUICK,
           "nsim": NSIM, "nperm": NPERM}
    cells = []
    for pi in (0.02, 0.044, 0.10, 0.15, 0.25, 0.40):
        for delta in (0.20, 0.30, 0.50):
            cells += cells_for(f"A|pi={pi}|delta={delta}", {"kind": "single", "pi": pi, "delta": delta},
                               ("lab 16/10x2", "34/34x2"), "lab")
    for wname, (pi, delta) in {"lab-fit": (0.044, 0.50), "fragile25": (0.25, 0.30)}.items():
        cells += cells_for(f"B|{wname}", {"kind": "single", "pi": pi, "delta": delta}, RECIPES, "lab")
    if DEV_P is not None:
        grid, w = dev_G()
        res["dev_fit_G"] = {f"{g:+.2f}": round(float(x), 4) for g, x in zip(grid, w)}
        cells += cells_for("C|dev-fit", {"kind": "mixture", "grid": grid, "w": w}, ("dev 8/6x3", "34/34x3"), "dev")

    with Pool(processes=7) as pool:
        nb = 20 if QUICK else 200
        g25 = pool.map(boot_one, range(nb))
        pis = np.array(g25) * 2
        q = {k: round(float(np.quantile(pis, v)), 4) for k, v in (("q025", .025), ("q50", .5), ("q975", .975))}
        boot = {"B": nb, "pi_quantiles": q, "share_pi_zero": round(float((pis < 1e-4).mean()), 3),
                "pi_mean": round(float(pis.mean()), 4), "pi_values": [round(float(x), 4) for x in pis]}
        (paths.OUT / "pi_bootstrap.json").write_text(json.dumps(boot, indent=1), encoding="utf-8")
        print("pi bootstrap", q, flush=True)
        for qn, pv in q.items():
            cells += cells_for(f"D|pi_{qn}={pv}", {"kind": "single", "pi": pv, "delta": 0.50}, ("lab 16/10x2",), "lab")
        out = {}
        for i, (k, v) in enumerate(pool.imap_unordered(run_cell, cells, chunksize=1)):
            out[k] = v
            if i % 20 == 0:
                print(f"{i + 1}/{len(cells)}", k, v, flush=True)
    res["pi_bootstrap"] = {k: v for k, v in boot.items() if k != "pi_values"}
    res["cells"] = dict(sorted(out.items()))
    name = "power_sensitivity_quick.json" if QUICK else "power_sensitivity.json"
    (paths.OUT / name).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("wrote", paths.OUT / name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
