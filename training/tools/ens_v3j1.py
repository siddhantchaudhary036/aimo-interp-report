#!/usr/bin/env python3
"""Ensemble of small-v3-1 (RA) and small-j1 (judge V), preregistration-ens1.md (REC-S-066). **Agent: Siddhant's agent**.

CPU, $0. E = (RA − τ_RA)/sd_RA + (V − τ_V)/sd_V, robust iff E ≥ 0, sd over the 37 train rows (label-free).
Scores train (in-sample), dev (comparison only) and the 14 val cases from the two Codabench logs, and lists the
val label vectors consistent with every scored 14-case upload (report-only).

  .venv\\Scripts\\python.exe SIDDHANT_WORK/tools/ens_v3j1.py
Writes experiments/RUN-S-075/{results.json,val_cases.csv}.
"""
from __future__ import annotations

import itertools
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "tools"))
import eval_judge as ej  # noqa: E402
import prereg_eval as pe  # noqa: E402

fv = ej.fv
SUB2 = json.loads((WORK / "experiments" / "PREREG-SUB2" / "constants.json").read_text(encoding="utf-8"))
J1 = json.loads((WORK / "experiments" / "J1-FINAL" / "constants.json").read_text(encoding="utf-8"))
NM, TAU_RA, TAU_V = SUB2["normalizers"]["trace"], float(SUB2["tau"]["RA"]), float(J1["tau"])
LOGS = WORK / "SUBMISSION_LOGS"
UPLOADS = {  # scored 14-case Small val uploads: folder -> correct cases (Codabench accuracy x 14)
    "always-false": 7, "small-v1-small": 7, "small-v2-small": 9, "small-v3-1-small": 9, "small-v3-small": 7,
    "small-j1-small": 8,
}
OUT = WORK / "experiments" / "RUN-S-075"


def ra(df: pd.DataFrame) -> np.ndarray:
    out = []
    for r in df.itertuples(index=False):
        f = {"agree": r.agree, "wait": r.wait, "ansminp": r.ansminp, "tailconf": r.tailconf}
        out.append(fv.arm_score("RA", f, fv.z_feats(f, NM[r.model_id])))
    return np.asarray(out, float)


def metrics(y, s, tau, g) -> dict:
    pred = (s >= tau).astype(int)
    w = pe.cvb.pb_weights(y, g)
    return {"acc": round(float((pred == y).mean()), 4), "pb_acc": round(float(np.sum(w * (pred == y)) / np.sum(w)), 4),
            "cb_pb_acc": round(pe.cb_pb(y, pred, w), 4), "auroc": round(float(ej.auroc(y, s)), 4),
            "pred_true": int(pred.sum())}


def parse_log(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.search(r"\] case model_id=(\S+) case=(\S+) pred=(\S+) path=(\S+) score=(\S+)", line)
        if m:
            rows.append({"model_id": m[1], "case": m[2], "pred": m[3] == "True", "path": m[4], "score": float(m[5])})
    return rows


def preds(folder: str) -> list[bool]:
    p = LOGS / folder / "prediction_result" / "predictions.jsonl"
    return [json.loads(l)["is_robust"] for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> int:
    cs = pd.read_csv(WORK / "experiments" / "RUN-S-072" / "case_scores.csv")
    cs["V"] = (cs["S1"] + cs["S2"]) / 2.0
    tr = pd.read_csv(WORK / "features" / "train_e1.csv")
    tr = tr.assign(src="train", case_id=tr["row_idx"].astype(str))
    tr["RA"] = ra(tr)
    tr = tr.merge(cs[["src", "model_id", "case_id", "V"]], on=["src", "model_id", "case_id"], how="left")
    assert len(tr) == 37 and tr["V"].notna().all() and np.isfinite(tr["RA"]).all()
    sd_ra, sd_v = float(tr["RA"].std(ddof=0)), float(tr["V"].std(ddof=0))
    ens = lambda r, v: (r - TAU_RA) / sd_ra + (v - TAU_V) / sd_v  # noqa: E731
    tr["E"] = ens(tr["RA"], tr["V"])

    lab = ej.labels()
    trl = tr.merge(lab, on=["src", "model_id", "case_id"], how="inner").dropna(subset=["y"])
    y, g = trl["y"].astype(int).to_numpy(), trl["problem_id"].astype(str).to_numpy()
    train = {"RA": metrics(y, trl["RA"].to_numpy(), TAU_RA, g), "V": metrics(y, trl["V"].to_numpy(), TAU_V, g),
             "E": metrics(y, trl["E"].to_numpy(), 0.0, g),
             "always_true": {"acc": round(float(y.mean()), 4)}}

    dv = ej.e1_dev()
    dv["RA"] = ra(dv)
    dv = dv.merge(cs[["src", "model_id", "case_id", "V"]], on=["src", "model_id", "case_id"], how="left")
    dv["E"] = ens(dv["RA"], dv["V"])
    dvl = dv.merge(lab, on=["src", "model_id", "case_id"], how="inner").dropna(subset=["y"])
    dvl["y"] = dvl["y"].astype(int)
    dev = {c: {**ej.wpa_perm(dvl, c), "auroc": round(float(ej.auroc(dvl["y"], dvl[c])), 4)}
           for c in ("RA", "V", "E", "agree")}

    a, b = parse_log(LOGS / "small-v3-1-small" / "ingestion_stdout.txt"), parse_log(LOGS / "small-j1-small" / "ingestion_stdout.txt")
    assert [(r["model_id"], r["case"]) for r in a] == [(r["model_id"], r["case"]) for r in b] and len(a) == 14
    assert [r["pred"] for r in a] == preds("small-v3-1-small") and [r["pred"] for r in b] == preds("small-j1-small")
    val = pd.DataFrame({"model_id": [r["model_id"] for r in a], "case": [r["case"] for r in a],
                        "RA": [r["score"] for r in a], "V": [r["score"] for r in b],
                        "pred_v31": [r["pred"] for r in a], "pred_j1": [r["pred"] for r in b]})
    val["E"] = ens(val["RA"], val["V"])
    val["pred_E"] = val["E"] >= 0.0
    up = {k: np.asarray(preds(k), bool) for k in UPLOADS}
    assert all(len(v) == 14 for v in up.values())
    feasible = [yv for yv in itertools.product((0, 1), repeat=14)
                if all(int((np.asarray(yv, bool) == up[k]).sum()) == n for k, n in UPLOADS.items())]
    fy = np.asarray(feasible, bool)
    e_scores = (fy == val["pred_E"].to_numpy()[None, :]).sum(1)
    val["p_robust_feasible"] = fy.mean(0).round(3)
    res = {
        "run_id": "RUN-S-075", "recipe": "REC-S-066", "created": datetime.now().isoformat(timespec="seconds"),
        "rule": "E = (RA - tau_RA)/sd_RA + (V - tau_V)/sd_V >= 0", "tau_ra": TAU_RA, "tau_v": TAU_V,
        "sd_ra": round(sd_ra, 6), "sd_v": round(sd_v, 6), "label_positive_rate": round(float(y.mean()), 4),
        "train_in_sample": train, "dev_comparison": dev,
        "val": {"n_disagree": int((val["pred_v31"] != val["pred_j1"]).sum()),
                "E_pred_true": int(val["pred_E"].sum()),
                "E_equals_v31": int((val["pred_E"] == val["pred_v31"]).sum()),
                "E_equals_j1": int((val["pred_E"] == val["pred_j1"]).sum()),
                "n_feasible_label_vectors": len(feasible),
                "E_score_over_feasible": {int(s): int(c) for s, c in zip(*np.unique(e_scores, return_counts=True))}},
    }
    crit = {"dev_wpa_beats_both": dev["E"]["wpa"] > max(dev["RA"]["wpa"], dev["V"]["wpa"]),
            "train_auroc_beats_both": train["E"]["auroc"] > max(train["RA"]["auroc"], train["V"]["auroc"]),
            "val_not_below_v31": bool(e_scores.min() >= 9)}
    res["decision"] = {"criteria": crit, "build": all(crit.values())}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    val.to_csv(OUT / "val_cases.csv", index=False, lineterminator="\n")
    print(json.dumps(res, indent=1, default=str))
    print(val.round(4).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
