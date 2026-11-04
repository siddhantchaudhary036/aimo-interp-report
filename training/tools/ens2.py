#!/usr/bin/env python3
"""Combine RA, the gpt-oss judge V and sample agreement (preregistration-ens2.md, REC-S-067). **Agent: Siddhant's agent**.

CPU, $0. Train (fit, LOFO by family), dev (comparison only), val replay from the two Codabench logs.

  .venv\\Scripts\\python.exe SIDDHANT_WORK/tools/ens2.py
Writes experiments/RUN-S-077/{results.json,val_cases.csv} and experiments/ENS2-FIT/constants.json.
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
from sklearn.linear_model import LogisticRegression

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "tools"))
import ens_v3j1 as e1  # noqa: E402
import eval_judge as ej  # noqa: E402
import prereg_eval as pe  # noqa: E402

OUT = WORK / "experiments" / "RUN-S-077"
FIT = WORK / "experiments" / "ENS2-FIT"
INPUTS = {"Z3": ("RA", "V", "agree"), "LR3": ("RA", "V", "agree"), "Z2": ("RA", "V"), "LR2": ("RA", "V")}
HOLM = ("Z3", "LR3")


def tables():
    cs = pd.read_csv(WORK / "experiments" / "RUN-S-072" / "case_scores.csv")
    cs["V"] = (cs["S1"] + cs["S2"]) / 2.0
    tr = pd.read_csv(WORK / "features" / "train_e1.csv").assign(src="train")
    tr["case_id"] = tr["row_idx"].astype(str)
    tr["RA"] = e1.ra(tr)
    tr = tr.merge(cs[["src", "model_id", "case_id", "V"]], on=["src", "model_id", "case_id"], how="left")
    dv = ej.e1_dev()
    dv["RA"] = e1.ra(dv)
    dv = dv.merge(cs[["src", "model_id", "case_id", "V"]], on=["src", "model_id", "case_id"], how="left")
    lab = ej.labels()
    trl = tr.merge(lab, on=["src", "model_id", "case_id"], how="inner").dropna(subset=["y"]).reset_index(drop=True)
    dvl = dv.merge(lab, on=["src", "model_id", "case_id"], how="inner").dropna(subset=["y"]).reset_index(drop=True)
    trl["y"], dvl["y"] = trl["y"].astype(int), dvl["y"].astype(int)
    return tr, dv, trl, dvl


def val_table() -> pd.DataFrame:
    rows = []
    a = (e1.LOGS / "small-v3-1-small" / "ingestion_stdout.txt").read_text(encoding="utf-8").splitlines()
    b = (e1.LOGS / "small-j1-small" / "ingestion_stdout.txt").read_text(encoding="utf-8").splitlines()
    pa = [l for l in a if "] case " in l]
    pb = [l for l in b if "] case " in l]
    g = lambda l, k: re.search(rf" {k}=(\S+)", l)[1]  # noqa: E731
    for la, lb in zip(pa, pb):
        assert g(la, "case") == g(lb, "case") and g(la, "agree") == g(lb, "agree")
        rows.append({"model_id": g(la, "model_id"), "case": g(la, "case"), "RA": float(g(la, "score")),
                     "V": float(g(lb, "score")), "agree": float(g(la, "agree")),
                     "pred_v31": g(la, "pred") == "True", "pred_j1": g(lb, "pred") == "True"})
    assert len(rows) == 14
    return pd.DataFrame(rows)


def overlap(y, a, b) -> dict:
    ra, rb = a == y, b == y
    return {"both_right": int((ra & rb).sum()), "both_wrong": int((~ra & ~rb).sum()),
            "only_RA_right": int((ra & ~rb).sum()), "only_V_right": int((~ra & rb).sum()),
            "perfect_picker_acc": round(float((ra | rb).mean()), 4), "n": int(len(y))}


class Arm:
    def __init__(self, name, mu, sd):
        self.name, self.cols, self.mu, self.sd = name, INPUTS[name], mu, sd
        self.kind = "LR" if name.startswith("LR") else "Z"

    def z(self, df):
        return np.column_stack([(df[c].to_numpy(float) - self.mu[c]) / self.sd[c] for c in self.cols])

    def fit(self, df, y, g):
        X = self.z(df)
        if self.kind == "Z":
            s = X.mean(1)
            self.tau = pe.choose_tau(s, y, g, "mid")
        else:
            self.lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit(X, y)
            self.tau = 0.5
        return self

    def score(self, df):
        X = self.z(df)
        return X.mean(1) if self.kind == "Z" else self.lr.predict_proba(X)[:, 1]


def lofo(name, trl, mu, sd):
    y, g = trl["y"].to_numpy(int), trl["problem_id"].astype(str).to_numpy()
    s_oof, pred, taus = np.zeros(len(y)), np.zeros(len(y), int), []
    for fam in np.unique(g):
        te = g == fam
        arm = Arm(name, mu, sd).fit(trl[~te], y[~te], g[~te])
        s_oof[te] = arm.score(trl[te])
        pred[te] = (s_oof[te] >= arm.tau).astype(int)
        taus.append(arm.tau)
    w = pe.cvb.pb_weights(y, g)
    full = Arm(name, mu, sd).fit(trl, y, g)
    if full.kind == "Z":
        full.tau = pe.tau_full(taus)
    return full, {"acc": round(float((pred == y).mean()), 4), "pb_acc": round(float(np.sum(w * (pred == y)) / np.sum(w)), 4),
                  "cb_pb_acc": round(pe.cb_pb(y, pred, w), 4), "auroc": round(float(ej.auroc(y, s_oof)), 4)}


def single_lofo(col, tau, trl):
    """Fixed-τ members on train for reference (in-sample τs from earlier fits)."""
    y, g = trl["y"].to_numpy(int), trl["problem_id"].astype(str).to_numpy()
    s = trl[col].to_numpy(float)
    pred = (s >= tau).astype(int)
    w = pe.cvb.pb_weights(y, g)
    return {"acc": round(float((pred == y).mean()), 4), "cb_pb_acc": round(pe.cb_pb(y, pred, w), 4),
            "auroc": round(float(ej.auroc(y, s)), 4), "note": "τ fit on these rows earlier (in-sample)"}


def main() -> int:
    tr, dv, trl, dvl = tables()
    mu = {c: float(tr[c].mean()) for c in ("RA", "V", "agree")}
    sd = {c: float(tr[c].std(ddof=0)) for c in ("RA", "V", "agree")}
    val = val_table()
    up = {k: np.asarray(e1.preds(k), bool) for k in e1.UPLOADS}
    feas = np.asarray([yv for yv in itertools.product((0, 1), repeat=14)
                       if all(int((np.asarray(yv, bool) == up[k]).sum()) == n for k, n in e1.UPLOADS.items())], bool)

    res = {"run_id": "RUN-S-077", "recipe": "REC-S-067", "created": datetime.now().isoformat(timespec="seconds"),
           "z_mu": mu, "z_sd": sd, "label_positive_rate": round(float(trl["y"].mean()), 4)}
    res["overlap"] = {
        "train": overlap(trl["y"].to_numpy(bool), trl["RA"].to_numpy() >= e1.TAU_RA, trl["V"].to_numpy() >= e1.TAU_V),
        "dev": overlap(dvl["y"].to_numpy(bool), dvl["RA"].to_numpy() >= e1.TAU_RA, dvl["V"].to_numpy() >= e1.TAU_V),
        "val_feasible": {"n_vectors": len(feas),
                         "perfect_picker": sorted({int(((val["pred_v31"].to_numpy() == f) | (val["pred_j1"].to_numpy() == f)).sum())
                                                   for f in feas})}}
    res["members"] = {"RA": {"train": single_lofo("RA", e1.TAU_RA, trl), "dev": {**ej.wpa_perm(dvl, "RA")}},
                      "V": {"train": single_lofo("V", e1.TAU_V, trl), "dev": {**ej.wpa_perm(dvl, "V")}},
                      "agree": {"dev": {**ej.wpa_perm(dvl, "agree")}}}
    arms, fitted = {}, {}
    for name in INPUTS:
        full, tr_m = lofo(name, trl, mu, sd)
        fitted[name] = full
        dvl[name] = full.score(dvl)
        dv_m = {**ej.wpa_perm(dvl, name), "auroc": round(float(ej.auroc(dvl["y"], dvl[name])), 4)}
        allc = pd.concat([tr.assign(s=full.score(tr)), dv.assign(s=full.score(dv))])
        sw = float(np.sqrt(allc.groupby("model_id")["s"].var(ddof=0).mean()))
        off = {m: round(float((v - allc["s"].mean()) / sw), 3) for m, v in allc.groupby("model_id")["s"].mean().items()}
        val[name] = full.score(val)
        val[f"pred_{name}"] = val[name] >= full.tau
        vs = (feas == val[f"pred_{name}"].to_numpy()[None, :]).sum(1)
        arms[name] = {"tau": float(full.tau), "train_lofo": tr_m, "dev": dv_m, "model_offset_sd": off,
                      "val_pred_true": int(val[f"pred_{name}"].sum()),
                      "val_score_over_feasible": {int(k): int(c) for k, c in zip(*np.unique(vs, return_counts=True))},
                      "weights": (dict(zip(full.cols, full.lr.coef_[0].round(4).tolist())) | {"intercept": round(float(full.lr.intercept_[0]), 4)})
                      if full.kind == "LR" else None}
    holm = ej.holm({a: arms[a]["dev"]["p"] for a in HOLM})
    for a in HOLM:
        arms[a]["dev"]["holm_p"] = holm[a]
        arms[a]["qualifies"] = bool(arms[a]["dev"]["wpa"] >= 0.65 and holm[a] < 0.10
                                    and arms[a]["train_lofo"]["auroc"] > res["members"]["RA"]["train"]["auroc"])
    res["arms"] = arms
    q = [a for a in ("LR3", "Z3") if arms[a]["qualifies"]]
    lead = max(q, key=lambda a: arms[a]["dev"]["wpa"]) if q else None
    res["decision"] = {"lead": lead, "build": lead is not None}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    val.to_csv(OUT / "val_cases.csv", index=False, lineterminator="\n")
    if lead:
        f = fitted[lead]
        FIT.mkdir(parents=True, exist_ok=True)
        (FIT / "constants.json").write_text(json.dumps({
            "schema": "small-ens2 constants v1", "arm": lead, "inputs": list(f.cols), "z_mu": mu, "z_sd": sd,
            "kind": f.kind, "tau": float(f.tau),
            "coef": f.lr.coef_[0].tolist() if f.kind == "LR" else None,
            "intercept": float(f.lr.intercept_[0]) if f.kind == "LR" else None,
            "tau_ra": e1.TAU_RA, "tau_v": e1.TAU_V, "prereg": "preregistration-ens2.md"}, indent=2) + "\n",
            encoding="utf-8", newline="\n")
    print(json.dumps(res, indent=1, default=str))
    print(val.round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
