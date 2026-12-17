"""Revision checks requested in review (2026-11-26). CPU only, seed 2026. Writes out/baselines.json.

1. Model-identity baseline (ZfSu 4): each case is scored by its model's robust rate on the OTHER problems (leave one
   problem out). Within-problem pairs always compare two different models, so this reader can exceed 0.5 although
   it carries no case-level information. WPA, 95% problem bootstrap, one-sided within-problem permutation p.
2. Validation drift (nPQj 5, ZfSu 7): eta^2 of model identity in RA's score and in its calls, per problem set, with
   the chance level (k-1)/(n-1), a permutation p (model labels shuffled across cases) and the bias-adjusted
   epsilon^2 = 1 - (1 - eta^2)(n - 1)/(n - k).
3. Spread of the perfect-detector expectation (Fig. 1 dashed line): a detector that knows each case's true class,
   with true classes drawn from the empirical-Bayes posterior, scored against the observed labels on the same mixed
   problems; mean and 95% interval over 10,000 draws, and the share of draws at or above the best observed reader.
4. Truncation in the test-retest run (ZfSu 6): share of samples that hit the 8,192-token cap, by model and
   condition, and accuracy of finished vs capped (forced-answer) samples.
5. Clean-lab mixed problems per model (kaiz) and per-case Bonferroni on the conditional null (ZfSu 5).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402

RNG = np.random.default_rng(2026)


def pair_wpa(score: np.ndarray, y: np.ndarray) -> float:
    r, n = score[y == 1], score[y == 0]
    return float(((r[:, None] > n[None, :]) + 0.5 * (r[:, None] == n[None, :])).mean())


def mixed_groups(d: pd.DataFrame):
    return [g for _, g in d.groupby("problem_id") if (g["y"] == 1).any() and (g["y"] == 0).any()]


def wpa_block(d: pd.DataFrame, col: str, nboot: int = 2000, nperm: int = 5000) -> dict:
    groups = mixed_groups(d)
    per = np.array([pair_wpa(g[col].to_numpy(float), g["y"].to_numpy(int)) for g in groups])
    obs = float(per.mean())
    boots = [per[RNG.integers(0, len(per), len(per))].mean() for _ in range(nboot)]
    null = np.zeros(nperm)
    for g in groups:
        s, y = g[col].to_numpy(float), g["y"].to_numpy(int)
        for i in range(nperm):
            null[i] += pair_wpa(s, RNG.permutation(y))
    null /= len(groups)
    return {"n_mixed": len(groups), "wpa": round(obs, 3),
            "ci95": [round(float(np.quantile(boots, .025)), 3), round(float(np.quantile(boots, .975)), 3)],
            "perm_p_one_sided": round(float(((null >= obs - 1e-12).sum() + 1) / (nperm + 1)), 4)}


def model_identity(name: str) -> dict:
    d = pd.read_csv(paths.cases(name), dtype={"case_id": str, "problem_id": str})
    d = d[d["y"].notna()].copy()
    d["y"] = d["y"].astype(int)
    d["model_rate_loo"] = [d[(d["model_id"] == r.model_id) & (d["problem_id"] != r.problem_id)]["y"].mean()
                           for r in d.itertuples()]
    return wpa_block(d, "model_rate_loo")


def eta2(x: np.ndarray, g: np.ndarray) -> float:
    tot = ((x - x.mean()) ** 2).sum()
    if tot <= 0:
        return float("nan")
    return float(sum(((x[g == k].mean() - x.mean()) ** 2) * (g == k).sum() for k in np.unique(g)) / tot)


def drift(nperm: int = 20000) -> dict:
    dc = pd.read_csv(paths.OUT / "drift_cases.csv")
    out = {}
    for s, d in dc.groupby("set", sort=False):
        g = d["model_id"].to_numpy()
        n, k = len(d), len(np.unique(g))
        row = {"n": n, "k_models": k, "chance_eta2": round((k - 1) / (n - 1), 3)}
        for col in ("RA", "RA_call"):
            x = d[col].astype(float).to_numpy()
            e = eta2(x, g)
            null = np.array([eta2(x, RNG.permutation(g)) for _ in range(nperm)])
            row[col] = {"eta2": round(e, 3), "perm_p": round(float(((null >= e - 1e-12).sum() + 1) / (nperm + 1)), 4),
                        "epsilon2": round(1 - (1 - e) * (n - 1) / (n - k), 3)}
        out[s] = row
    return out


def oracle_spread(rows: pd.DataFrame, best: float, ndraw: int = 10000) -> dict:
    lab = rows[rows["label"].isin(["robust", "spurious"])].copy()
    lab["y"] = (lab["label"] == "robust").astype(int)
    groups = mixed_groups(lab)
    pr = [g["eb_p_true_robust"].to_numpy() for g in groups]
    ps = [g["eb_p_true_spurious"].to_numpy() for g in groups]
    ys = [g["y"].to_numpy() for g in groups]
    draws = np.empty(ndraw)
    for i in range(ndraw):
        tot = 0.0
        for a, b, y in zip(pr, ps, ys):
            u = RNG.random(len(y))
            truth = np.where(u < a, 1.0, np.where(u < a + b, 0.0, 0.5))   # robust / non-robust / in between
            tot += pair_wpa(truth, y)
        draws[i] = tot / len(groups)
    return {"n_mixed": len(groups), "mean": round(float(draws.mean()), 3),
            "ci95": [round(float(np.quantile(draws, .025)), 3), round(float(np.quantile(draws, .975)), 3)],
            "best_observed_reader_wpa": best, "share_draws_ge_best": round(float((draws >= best - 1e-9).mean()), 4)}


def truncation() -> dict:
    rows = []
    for f in sorted(paths.need(paths.RETEST_RAW, "raw test-retest samples").rglob("samples.jsonl")):
        rows += [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    s = pd.DataFrame(rows)
    s["capped"] = ~s["finished"].astype(bool)
    by = s.groupby(["model_id", "family"])["capped"].mean().round(3).unstack().to_dict("index")
    return {"n_samples": int(len(s)), "capped_share": round(float(s["capped"].mean()), 3),
            "capped_share_by_model_family": by,
            "capped_share_by_model": s.groupby("model_id")["capped"].mean().round(3).to_dict(),
            "accuracy_finished": round(float(s.loc[~s["capped"], "correct"].mean()), 3),
            "accuracy_capped_forced_answer": round(float(s.loc[s["capped"], "correct"].mean()), 3)}


def lab_structure() -> dict:
    lab = pd.read_csv(paths.OUT / "lab_rows_mechanics.csv")
    lab = lab.rename(columns={"model": "model_id"})
    lb = lab[lab["label"].isin(["robust", "spurious"])].copy()
    lb["y"] = (lb["label"] == "robust").astype(int)
    mixed = [g for g in mixed_groups(lb)]
    mm = pd.concat(mixed)
    sp = lab[lab["label"] == "spurious"].sort_values("null_pvalue")
    n = len(lab)
    return {
        "n_mixed": len(mixed),
        "mixed_problems_labelled_by_model": mm.groupby("model_id")["problem_id"].nunique().to_dict(),
        "mixed_problems_nonrobust_by_model": mm[mm["y"] == 0].groupby("model_id")["problem_id"].nunique().to_dict(),
        "nonrobust_labels_by_model": sp.groupby("model_id").size().to_dict(),
        "bonferroni_alpha_all_rows": round(0.05 / n, 6),
        "nonrobust_rows": sp[["problem_id", "model_id", "null_pvalue", "eb_p_true_spurious"]].round(5).to_dict("records"),
        "n_significant_bonferroni_all_rows": int((sp["null_pvalue"] < 0.05 / n).sum()),
        "n_significant_bonferroni_nonrobust_rows": int((sp["null_pvalue"] < 0.05 / len(sp)).sum()),
        "expected_truly_fragile_cases_lab_fit": round(0.044 * n, 1),
        "n_posterior_fragile_ge_0.8": int((lab["eb_p_true_spurious"] >= 0.8).sum()),
    }


def main() -> int:
    rt = pd.read_csv(paths.OUT / "reader_table.csv")
    best_dev = float(rt[(rt["dataset"] == "dev")]["wpa"].max())
    best_lab = float(rt[(rt["dataset"] == "lab")]["wpa"].max())
    res = {"model_identity": {"dev": model_identity("dev"), "lab": model_identity("lab")},
           "drift": drift(),
           "oracle_spread": {"lab": oracle_spread(pd.read_csv(paths.OUT / "lab_rows_mechanics.csv"), round(best_lab, 3))},
           "lab": lab_structure()}
    if paths.DEV_COUNTS.exists():
        res["oracle_spread"]["dev"] = oracle_spread(pd.read_csv(paths.DEV_COUNTS), round(best_dev, 3))
    try:
        res["truncation_retest"] = truncation()
    except SystemExit as e:
        print(e)
    (paths.OUT / "baselines.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "lab"}, indent=1, default=str))
    print(json.dumps(res["lab"], indent=1, default=str)[:1500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
