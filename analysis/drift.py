"""C3: why a reader calibrated on one problem set turns into a per-model constant on another.
**Agent: Siddhant's agent** (2026-11-03). CPU only, $0.

RA = 0.5 (Phi(-z_wait) + Phi(z_ansminp)) with per-model normalisers frozen on train-main-v2 (the shipped small-v3-1
rule, tau 0.3886). For each problem set (train, clean lab, dev, Codabench val from the small-v3-1 log) and model:
mean z of each member under the frozen normalisers, share predicted robust, the labelled robust rate, and the share
of RA's variance explained by model identity (eta^2). Writes writeup/out/drift.json and drift_cases.csv.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
if paths.RELEASE:  # needs inputs we do not release; its outputs are in outputs/
    paths.need(None, "the Codabench ingestion log of small-v3-1")
HERE = Path(__file__).resolve().parent
WU = HERE.parent
WORK = WU.parent
sys.path[:0] = [str(paths.TOOLS)]
import ens_v3j1 as ev  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
OUT = paths.OUT
NM, TAU = ev.NM, ev.TAU_RA


def zcols(df: pd.DataFrame) -> pd.DataFrame:
    zw, za = [], []
    for r in df.itertuples(index=False):
        n = NM[r.model_id]
        zw.append((r.wait - n["wait"]["mean"]) / n["wait"]["std"])
        za.append((r.ansminp - n["ansminp"]["mean"]) / n["ansminp"]["std"])
    df = df.copy()
    df["z_wait"], df["z_ansminp"] = zw, za
    df["RA"] = ev.ra(df)
    df["RA_call"] = df["RA"] >= TAU
    return df


def val_cases() -> pd.DataFrame:
    rows = []
    p = paths.need(WORK / "SUBMISSION_LOGS" / "small-v3-1-small" / "ingestion_stdout.txt" if paths.WORK else None, "Codabench ingestion log of small-v3-1")
    for line in p.read_text(encoding="utf-8").splitlines():
        m = re.search(r"\] case model_id=(\S+) case=(\S+) pred=(\S+) path=(\S+) score=(\S+).*?agree=(\S+) wait=(\S+) "
                      r"ansminp=(\S+)", line)
        if m:
            rows.append({"model_id": m[1], "case_id": m[2], "agree": float(m[6]), "wait": float(m[7]),
                         "ansminp": float(m[8]), "tailconf": np.nan, "logged_pred": m[3] == "True"})
    return pd.DataFrame(rows)


def eta2(df: pd.DataFrame, col: str, by: str = "model_id") -> float:
    tot = float(((df[col] - df[col].mean()) ** 2).sum())
    within = float(((df[col] - df.groupby(by)[col].transform("mean")) ** 2).sum())
    return 1 - within / tot if tot > 0 else float("nan")


def main() -> int:
    sets = {}
    tr = pd.read_csv(OUT / "cases_train.csv")
    sets["train (fit set)"] = tr
    sets["clean lab"] = pd.read_csv(OUT / "cases_lab.csv")
    sets["dev split"] = pd.read_csv(paths.cases("dev"))
    v = val_cases()
    sets["Codabench val"] = v
    res, allrows = {}, []
    for name, df in sets.items():
        d = zcols(df[df["wait"].notna() & df["ansminp"].notna()])
        if "logged_pred" in d:
            assert (d["RA_call"] == d["logged_pred"]).all(), "val replay must match the logged calls"
        per = {}
        for m, g in d.groupby("model_id"):
            yy = g["y"].dropna() if "y" in g else pd.Series(dtype=float)
            per[m] = {"n": int(len(g)), "mean_z_wait": round(float(g["z_wait"].mean()), 2),
                      "mean_z_ansminp": round(float(g["z_ansminp"].mean()), 2),
                      "share_called_robust": round(float(g["RA_call"].mean()), 2),
                      "labelled_robust_rate": round(float(yy.mean()), 2) if len(yy) else None}
        res[name] = {"n": int(len(d)), "eta2_model_RA": round(eta2(d, "RA"), 3),
                     "eta2_model_call": round(eta2(d.assign(c=d["RA_call"].astype(float)), "c"), 3),
                     "per_model": per}
        allrows.append(d.assign(set=name)[["set", "model_id", "case_id", "z_wait", "z_ansminp", "RA", "RA_call"]])
    (OUT / "drift.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    pd.concat(allrows).to_csv(OUT / "drift_cases.csv", index=False, lineterminator="\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
