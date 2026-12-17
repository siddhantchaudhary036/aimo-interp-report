"""Score G2 (RUN-S-086) under PREREG-G2.md. **Agent: Siddhant's agent** (2026-11-03). CPU only.

Compares the fresh labels with Meghna's labels.csv on the 21 mixed rows: 3x3 table, agreement, Cohen's kappa
(bootstrap over problems), repeat shares, and whether they fall in the model's 90% predictive interval (parametric
bootstrap from the lab-fit empirical-Bayes world, 2,000 draws). Writes writeup/out/relabel_results.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WU = HERE.parent
WORK = WU.parent
sys.path.insert(0, str(WU / "robustlabel"))
import labelmech as lm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
OUT = paths.OUT
RAW = paths.RETEST_RAW
CATS = ["robust", "spurious", "unlabeled"]


def fresh() -> pd.DataFrame:
    rows = []
    for f in RAW.rglob("samples.jsonl"):
        rows += [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    s = pd.DataFrame(rows)
    g = s.groupby(["problem_id", "model_id", "family"])["correct"].agg(["sum", "count"]).unstack("family")
    out = pd.DataFrame({"c0": g[("sum", "original")], "n0": g[("count", "original")],
                        "cd": g[("sum", "distractor")], "nd": g[("count", "distractor")],
                        "cr": g[("sum", "rephrase")], "nr": g[("count", "rephrase")]}).reset_index()
    out["label2"] = [lm.label_of(int(r.c0), int(r.n0), [int(r.cd), int(r.cr)], [int(r.nd), int(r.nr)])
                     for r in out.itertuples()]
    out["acc0_fresh"] = out["c0"] / out["n0"]
    return out, s


def main() -> int:
    f, s = fresh()
    lab = pd.read_csv(OUT / "lab_rows_mechanics.csv").rename(columns={"model": "model_id"})
    d = lab.merge(f, on=["problem_id", "model_id"], how="inner")
    a, b = d["label"].to_numpy(), d["label2"].to_numpy()
    tab = pd.crosstab(pd.Categorical(a, CATS), pd.Categorical(b, CATS), dropna=False)
    rng = np.random.default_rng(1234)
    probs = d["problem_id"].unique()
    kb = []
    for _ in range(2000):
        dr = rng.choice(probs, len(probs))
        ii = np.concatenate([np.flatnonzero(d["problem_id"].to_numpy() == p) for p in dr])
        kb.append(lm.cohen_kappa(a[ii], b[ii]))
    # predictive interval: second labels drawn from the EB posterior of each row's (p, deltas), first labels fixed
    lmj = json.loads((OUT / "label_mechanics.json").read_text(encoding="utf-8"))
    G = {float(k): v for k, v in lmj["lab"]["eb"]["G"].items()}
    dg, gw = np.array(list(G)), np.array(list(G.values()))
    sim_k, sim_rep = [], []
    for _ in range(2000):
        lb = []
        for r in d.itertuples():
            p = (r.c0_x + r.cd_x + r.cr_x) / 36.0 if hasattr(r, "c0_x") else (r.c0 + r.cd + r.cr) / 36.0
            dd = rng.choice(dg, 2, p=gw / gw.sum())
            c0 = rng.binomial(16, p); c1 = rng.binomial(10, min(max(p - dd[0], 0), 1))
            c2 = rng.binomial(10, min(max(p - dd[1], 0), 1))
            lb.append(lm.label_of(c0, 16, [c1, c2], [10, 10]))
        lb = np.array(lb)
        sim_k.append(lm.cohen_kappa(a, lb))
        sp = a == "spurious"
        sim_rep.append(float((lb[sp] == "spurious").mean()) if sp.any() else np.nan)
    obs_rep = float((b[a == "spurious"] == "spurious").mean()) if (a == "spurious").any() else None
    res = {"run": "RUN-S-086", "n_rows": int(len(d)), "n_samples": int(len(s)),
           "truncated_share": round(float((~s["finished"]).mean()), 3),
           "table_first_x_second": tab.to_dict(),
           "agree_3class": round(float((a == b).mean()), 3),
           "kappa": round(lm.cohen_kappa(a, b), 3),
           "kappa_ci": [round(float(np.nanpercentile(kb, 2.5)), 3), round(float(np.nanpercentile(kb, 97.5)), 3)],
           "spurious_repeat_share": obs_rep,
           "robust_repeat_share": round(float((b[a == "robust"] == "robust").mean()), 3),
           "model_90pct_kappa": [round(float(np.nanpercentile(sim_k, 5)), 3), round(float(np.nanpercentile(sim_k, 95)), 3)],
           "model_90pct_spurious_repeat": [round(float(np.nanpercentile(sim_rep, 5)), 3),
                                           round(float(np.nanpercentile(sim_rep, 95)), 3)],
           "base_acc_test_retest_corr": round(float(np.corrcoef(d["base_acc"], d["acc0_fresh"])[0, 1]), 3),
           "rows": d[["problem_id", "model_id", "base_acc", "acc0_fresh", "label", "label2"]].round(3).to_dict("records")}
    (OUT / "relabel_results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1, default=str))
    print(pd.DataFrame(res["rows"]).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
