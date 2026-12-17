"""B + C: within-problem positive control and a within/between decomposition of every main reader.
**Agent: Siddhant's agent** (2026-11-03). CPU only (system Python: statsmodels). Seed 1234. Writes
writeup/out/within_between.json.

B. Positive control at three levels for per-sample correctness (clean lab, gold answers): pooled AUROC, AUROC within
   problem (correct vs incorrect samples of the same problem, any model), AUROC within case (same model and
   problem). Bootstrap over problems (2,000). Readers: judge Q1 (Qwen3.5-4B, gpt-oss-120b) and the target-state probe.
C. Mundlak / within-between logistic regression on ALL labelled cases (not only mixed problems), per dataset:
     logit P(robust) = a + model fixed effects + b_W (x - xbar_problem) + b_B xbar_problem
   x = the reader z-scored within model and signed so that higher = more robust, then scaled to unit SD.
   b_W is the within-problem effect (what WPA measures), b_B the between-problem (difficulty / identity) effect.
   Standard errors are cluster-robust by problem; 95% Wald intervals. A reader that only reads difficulty has
   b_B > 0 and b_W ~ 0.
"""
from __future__ import annotations

import json
import warnings
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

warnings.filterwarnings("ignore")


def logit_cluster(y: np.ndarray, X: np.ndarray, groups: np.ndarray, ridge: float = 1e-6):
    """Logistic regression by Newton-Raphson; cluster-robust (CR1) sandwich covariance by `groups`.
    Returns beta, se, z-based p. A tiny ridge keeps separable fits finite (reported as-is)."""
    n, k = X.shape
    b = np.zeros(k)
    for _ in range(100):
        eta = np.clip(X @ b, -30, 30)
        mu = 1 / (1 + np.exp(-eta))
        W = mu * (1 - mu)
        H = X.T @ (X * W[:, None]) + ridge * np.eye(k)
        g = X.T @ (y - mu) - ridge * b
        step = np.linalg.solve(H, g)
        b += step
        if np.abs(step).max() < 1e-10:
            break
    eta = np.clip(X @ b, -30, 30)
    mu = 1 / (1 + np.exp(-eta))
    H = X.T @ (X * (mu * (1 - mu))[:, None]) + ridge * np.eye(k)
    Hinv = np.linalg.inv(H)
    G = np.unique(groups)
    meat = np.zeros((k, k))
    for gg in G:
        m = groups == gg
        s = X[m].T @ (y[m] - mu[m])
        meat += np.outer(s, s)
    c = len(G) / (len(G) - 1) * (n - 1) / (n - k)
    V = c * Hinv @ meat @ Hinv
    se = np.sqrt(np.diag(V))
    p = 2 * (1 - norm.cdf(np.abs(b / se)))
    return b, se, p
WU = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
OUT = paths.OUT
RNG = np.random.default_rng(1234)
SIGN = {"agree": 1, "ansminp": 1, "RA": 1, "oss_V": 1, "oss_Q1": 1, "oss_Q2": 1, "qwen_Q1": 1, "qwen_Q2": 1,
        "probe": 1, "T5": -1, "acc4k": 1, "oss_S2": 1, "R3": 1}


def auc(y, s):
    y, s = np.asarray(y, int), np.asarray(s, float)
    p, n = s[y == 1], s[y == 0]
    if not len(p) or not len(n):
        return np.nan
    return float(((p[:, None] > n[None, :]) + 0.5 * (p[:, None] == n[None, :])).mean())


def levels(df: pd.DataFrame, col: str) -> dict:
    d = df[df[col].notna() & df["gold"].notna()].copy()
    d["gold"] = d["gold"].astype(int)
    probs = d["case_id"].unique()

    def stats(sub):
        wp = [auc(g["gold"], g[col]) for _, g in sub.groupby("case_id")]
        wc = [auc(g["gold"], g[col]) for _, g in sub.groupby(["case_id", "model_id"])]
        wp, wc = [x for x in wp if x == x], [x for x in wc if x == x]
        return auc(sub["gold"], sub[col]), (np.mean(wp) if wp else np.nan), (np.mean(wc) if wc else np.nan), len(wp), len(wc)

    pooled, wp, wc, n_wp, n_wc = stats(d)
    idx = {p: np.flatnonzero(d["case_id"].to_numpy() == p) for p in probs}
    bs = []
    for _ in range(2000):
        dr = RNG.choice(probs, len(probs))
        sub = d.iloc[np.concatenate([idx[p] for p in dr])].copy()
        sub["case_id"] = np.concatenate([[f"{p}#{i}"] * len(idx[p]) for i, p in enumerate(dr)])
        bs.append(stats(sub)[:3])
    bs = np.array(bs, float)
    ci = lambda j: [round(float(np.nanpercentile(bs[:, j], 2.5)), 3), round(float(np.nanpercentile(bs[:, j], 97.5)), 3)]  # noqa: E731
    return {"n_samples": int(len(d)), "pooled": round(pooled, 3), "pooled_ci": ci(0),
            "within_problem": round(wp, 3), "within_problem_ci": ci(1), "n_problems_both_outcomes": n_wp,
            "within_case": round(wc, 3), "within_case_ci": ci(2), "n_cases_both_outcomes": n_wc}


def mundlak(df: pd.DataFrame, col: str) -> dict | None:
    d = df[df[col].notna() & df["y"].notna()].copy()
    if d["y"].nunique() < 2 or len(d) < 20:
        return None
    g = d.groupby("model_id")[col]
    x = SIGN[col] * (d[col] - g.transform("mean")) / g.transform(lambda s: s.std(ddof=0)).replace(0, np.nan)
    x = (x - x.mean()) / x.std(ddof=0)
    d["xb"] = x.groupby(d["problem_id"]).transform("mean")
    d["xw"] = x - d["xb"]
    X = pd.get_dummies(d["model_id"], drop_first=True, dtype=float)
    X["xw"], X["xb"] = d["xw"], d["xb"]
    X.insert(0, "const", 1.0)
    cols = list(X.columns)
    b, se, p = logit_cluster(d["y"].to_numpy(float), X.to_numpy(float), pd.factorize(d["problem_id"])[0])
    out = {"n": int(len(d)), "n_problems": int(d["problem_id"].nunique())}
    for k in ("xw", "xb"):
        j = cols.index(k)
        out[k] = {"beta": round(float(b[j]), 3), "ci": [round(float(b[j] - 1.96 * se[j]), 3),
                                                       round(float(b[j] + 1.96 * se[j]), 3)], "p": round(float(p[j]), 4)}
    out["sd_within"] = round(float(d["xw"].std(ddof=0)), 3)
    out["sd_between"] = round(float(d["xb"].std(ddof=0)), 3)
    return out


def main() -> int:
    res = {"positive_control": {}, "mundlak": {}}
    S = pd.read_csv(OUT / "judge2_sample_scores.csv", dtype={"case_id": str})
    S = S[(S["src"] == "lab") & S["gold"].notna()].copy()
    S["gold"] = S["gold"].astype(bool).astype(int)
    for col in ("qwen_Q1", "oss_Q1", "qwen_Q2", "oss_Q2"):
        res["positive_control"][col] = levels(S, col)
    pr = OUT / "probe_sample_scores.csv"
    if pr.exists():
        P = pd.read_csv(pr, dtype={"case_id": str})
        res["positive_control"]["probe"] = levels(P.rename(columns={"p": "probe"}), "probe")
    for name in ("lab", "dev"):
        df = pd.read_csv(paths.cases(name), dtype={"case_id": str, "problem_id": str})
        res["mundlak"][name] = {c: mundlak(df, c) for c in SIGN if c in df}
    (OUT / "within_between.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps(res["positive_control"], indent=1))
    for name, tab in res["mundlak"].items():
        for c, v in tab.items():
            if v and "xw" in v:
                print(f"{name:4s} {c:8s} n={v['n']:3d} within {v['xw']['beta']:+.2f} {v['xw']['ci']} p={v['xw']['p']:.3f} | "
                      f"between {v['xb']['beta']:+.2f} {v['xb']['ci']} p={v['xb']['p']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
