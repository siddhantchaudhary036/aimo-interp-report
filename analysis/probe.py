"""G1b: target-model hidden-state probes (PREREG-G1.md). **Agent: Siddhant's agent** (2026-11-03). CPU only.

Primary (pre-registered): state at generated position 4,096, depth 0.50; per model, standardise + logistic
regression (C = 1.0, class-balanced), leave-one-problem-out on the clean-lab samples only (non-leaked). Per-sample
P(correct) -> positive control AUROC; case score = mean over the 4 samples -> the PROBE robustness reader.
Report-only: the full position x depth grid; lab-fitted probes applied to the dev split (evaluation only, no fitting
on leaked rows). Writes writeup/out/probe_results.json and probe_case_scores.csv.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
if paths.RELEASE:  # needs inputs we do not release; its outputs are in outputs/
    paths.need(None, "residual states from gpu/modal_states2.py")
HERE = Path(__file__).resolve().parent
WU = HERE.parent
WORK = WU.parent
sys.path[:0] = [str(HERE)]
import reader_table as rtab  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
OUT = paths.OUT
ST = paths.need(WORK / "data" / "modal" / "RUN-S-080" / "states_v2" if paths.WORK else None, "residual states from gpu/modal_states2.py")
MODELS = ("Qwen/Qwen3.5-4B", "Skywork/Skywork-OR1-Math-7B", "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B")
POS, DEP = 3, 1          # position 4096, depth 0.50 (pre-registered)
SEED = 1234


def load(model: str, phase: str, golds: dict, src: str):
    z = np.load(ST / model.replace("/", "__") / f"{phase}.npz")
    ids, ks = [str(x) for x in z["ids"]], z["k"].astype(int)
    y = np.array([golds[f"{src}|{model}|{i}"][k] for i, k in zip(ids, ks)], dtype=float)
    return z["states"].astype(np.float32), np.array(ids), ks, y, z["positions"], z["depths"]


def lopo(X, y, groups):
    p = np.full(len(y), np.nan)
    for g in np.unique(groups):
        te = groups == g
        tr = ~te
        if len(np.unique(y[tr])) < 2:
            p[te] = y[tr].mean()
            continue
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000))
        m.fit(X[tr], y[tr])
        p[te] = m.predict_proba(X[te])[:, 1]
    return p


def main() -> int:
    rng = np.random.default_rng(SEED)
    golds = json.loads((WU / "gpu" / "data" / "golds_v2.json").read_text(encoding="utf-8"))
    res = {"primary": {}, "grid": {}, "dev_transfer": {}}
    case_rows, all_s = [], []
    for m in MODELS:
        S, ids, ks, y, positions, depths = load(m, "heldout", golds, "lab")
        Sd, idd, kd, yd, _, _ = load(m, "dev", golds, "dev")
        p = lopo(S[:, POS, DEP], y, ids)
        all_s.append(pd.DataFrame({"model_id": m, "case_id": ids, "k": ks, "gold": y, "p": p}))
        for pi in range(S.shape[1]):
            for di in range(S.shape[2]):
                pp = lopo(S[:, pi, di], y, ids)
                res["grid"][f"{m}|pos{int(positions[pi])}|d{float(depths[di]):.2f}"] = round(rtab.auroc(y, pp), 3)
        mdl = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000))
        mdl.fit(S[:, POS, DEP], y)
        pdv = mdl.predict_proba(Sd[:, POS, DEP])[:, 1]
        res["dev_transfer"][m] = {"auroc_per_sample": round(rtab.auroc(yd, pdv), 3), "n": int(len(yd)),
                                  "base_rate": round(float(yd.mean()), 3)}
        dv = pd.DataFrame({"model_id": m, "case_id": idd, "p": pdv}).groupby(["model_id", "case_id"])["p"].mean()
        for (mm, c), v in dv.items():
            case_rows.append({"src": "dev", "model_id": mm, "case_id": c, "probe": v})
    A = pd.concat(all_s)
    A.to_csv(OUT / "probe_sample_scores.csv", index=False, lineterminator="\n")
    # positive control, pooled over models, bootstrap over problems
    probs = A["case_id"].unique()
    idx = {g: np.flatnonzero(A["case_id"].to_numpy() == g) for g in probs}
    yv, pv = A["gold"].to_numpy(int), A["p"].to_numpy(float)
    bs = [rtab.auroc(yv[ii], pv[ii]) for ii in (np.concatenate([idx[g] for g in rng.choice(probs, len(probs))])
                                                 for _ in range(2000))]
    res["primary"]["per_sample_auroc_pooled"] = {"auroc": round(rtab.auroc(yv, pv), 3),
                                                 "ci": [round(float(np.nanpercentile(bs, 2.5)), 3),
                                                        round(float(np.nanpercentile(bs, 97.5)), 3)],
                                                 "n": int(len(yv)), "base_rate": round(float(yv.mean()), 3)}
    res["primary"]["per_sample_auroc_by_model"] = {m: round(rtab.auroc(g["gold"], g["p"]), 3) for m, g in A.groupby("model_id")}
    lab_case = A.groupby(["model_id", "case_id"])["p"].mean().rename("probe").reset_index()
    case_rows += [{"src": "lab", **r} for r in lab_case.to_dict("records")]
    pd.DataFrame(case_rows).to_csv(OUT / "probe_case_scores.csv", index=False, lineterminator="\n")
    # robustness reader on the clean lab (z within model)
    lab = rtab.lab_cases().merge(lab_case, on=["model_id", "case_id"], how="left")
    lab["z_probe"] = rtab.zwithin(lab, "probe")
    mm = rtab.metrics(lab, "z_probe", rng)
    res["primary"]["robustness_lab"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in mm.items()}
    # case-level: does the probe track the case's accuracy (independent K4 gold, acc4k)?
    res["primary"]["spearman_probe_acc4k_lab"] = round(float(lab[["probe", "acc4k"]].corr("spearman").iloc[0, 1]), 3)
    (OUT / "probe_results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "grid"}, indent=1, default=float))
    g = pd.Series(res["grid"])
    print("grid (AUROC per model/pos/depth):")
    print(g.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
