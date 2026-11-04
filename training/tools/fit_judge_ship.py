#!/usr/bin/env python3
"""small-j1 arm choice and threshold (preregistration-judge-ship.md §2–3, REC-S-065). **Agent: Siddhant's agent**.

CPU, $0. Inputs: RUN-S-072 gpt-oss answers (experiments/RUN-S-072/case_scores.csv: S1, S2, agree per case),
train-main-v2 labels and Meghna's dev split (dev: arm choice only, nothing fit on it).

  .venv\\Scripts\\python.exe SIDDHANT_WORK/tools/fit_judge_ship.py
Writes experiments/J1-FINAL/{constants.json,decision.json} and experiments/RUN-S-073/results.json.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "tools"))
import eval_judge as ej  # noqa: E402
import prereg_eval as pe  # noqa: E402

PREREG = WORK / "preregistration-judge-ship.md"
OUT = WORK / "experiments" / "J1-FINAL"
RUN = WORK / "experiments" / "RUN-S-073"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def scores(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["V"] = (df["S1"] + df["S2"]) / 2.0
    df["VA"] = (df["V"] + df["agree"]) / 2.0
    return df


def lofo_tau(s: np.ndarray, y: np.ndarray, g: np.ndarray) -> tuple[float, np.ndarray, list]:
    pred, taus = np.zeros(len(y), dtype=int), []
    for fam in np.unique(g):
        te = g == fam
        tau = pe.choose_tau(s[~te], y[~te], g[~te], "mid")
        taus.append(tau)
        pred[te] = (s[te] >= tau).astype(int)
    return pe.tau_full(taus), pred, taus


def main() -> int:
    cs = scores(pd.read_csv(WORK / "experiments" / "RUN-S-072" / "case_scores.csv"))
    lab = cs.merge(ej.labels(), on=["src", "model_id", "case_id"], how="inner")
    lab = lab[lab["y"].notna()].copy()
    lab["y"] = lab["y"].astype(int)
    dev, tr = lab[lab.src == "dev"], lab[lab.src == "train"].reset_index(drop=True)

    dev_w = {a: ej.wpa_perm(dev, a) for a in ("V", "VA", "agree", "RA")}
    arm = "VA" if dev_w["VA"]["wpa"] >= dev_w["V"]["wpa"] else "V"

    s, y, g = tr[arm].to_numpy(float), tr["y"].to_numpy(int), tr["problem_id"].astype(str).to_numpy()
    tau, pred, taus = lofo_tau(s, y, g)
    w = pe.cvb.pb_weights(y, g)
    pb = float(np.sum(w * (pred == y)) / np.sum(w))
    share = {src: cs[cs.src == src].assign(p=lambda d: d[arm] >= tau).groupby("model_id")["p"].mean().round(3).to_dict()
             for src in ("train", "dev")}
    off = ej.offset_gate(cs, arm)
    res = {
        "run_id": "RUN-S-073", "recipe": "REC-S-065", "created": datetime.now().isoformat(timespec="seconds"),
        "prereg_sha256": sha(PREREG), "arm": arm, "dev_wpa": dev_w,
        "dev_auroc": {a: ej.auroc(dev["y"], dev[a]) for a in ("V", "VA", "agree")},
        "train": {"tau": tau, "fold_taus": [round(t, 6) for t in taus], "lofo_pb_acc": round(pb, 4),
                  "lofo_cb_pb_acc": round(pe.cb_pb(y, pred, w), 4), "auroc": ej.auroc(y, s),
                  "n": int(len(y)), "always_true_pb": round(float(np.sum(w * y) / np.sum(w)), 4)},
        "label_positive_rate": round(float(y.mean()), 4),
        "share_predicted_robust": share, "offset": off,
    }
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    consts = {"schema": "small-j1 constants v1", "created": res["created"], "arm": arm, "tau": tau,
              "questions": ["S1", "S2"], "judge": "openai/gpt-oss-120b", "judge_date": "2026-10-13",
              "k_eval": 4, "cap_eval": 4096, "prereg": "preregistration-judge-ship.md", "prereg_sha256": sha(PREREG)}
    (OUT / "constants.json").write_text(json.dumps(consts, indent=2) + "\n", encoding="utf-8", newline="\n")
    (OUT / "decision.json").write_text(json.dumps({"ship": "small-j1", "arm": arm, "tau": tau,
                                                   "constants_sha256": sha(OUT / "constants.json"),
                                                   "evidence": "RUN-S-073"}, indent=2) + "\n",
                                       encoding="utf-8", newline="\n")
    print(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
