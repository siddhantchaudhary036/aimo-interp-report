#!/usr/bin/env python3
"""Per-model offset check of the v4 members (lesson 2026-10-12, STEERING/06). **Agent: Siddhant's agent**. CPU, $0, label-free.

For each model: share of cases with t5 == 0, and mean / sd of the T5 member Phi(-z_t5), the ansminp member
Phi(z_ansminp) and the RT score, on the train rows, Meghna's held-out problems (3 models) and, for Olmo, the
lab-v1 and smoke rows (t5 from stored ids). A member whose per-model means differ by more than ~0.3 of its
within-model SD, while carrying little within-model spread, acts as a model-identity offset.

  .venv\\Scripts\\python.exe SIDDHANT_WORK/tools/offset_check_v4.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path(__file__).resolve().parents[1]
for p in (WORK / "v2", WORK / "v4"):
    sys.path.insert(0, str(p))
import features_v2 as fv  # noqa: E402
import features_v4 as fv4  # noqa: E402

C = json.loads((WORK / "experiments" / "PREREG-V4" / "constants.json").read_text(encoding="utf-8"))
NORMS = C["normalizers"]


def members(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in df.itertuples(index=False):
        f = {"wait": r.wait, "ansminp": r.ansminp, "t5": r.t5}
        z = fv4.z_all(f, NORMS[r.model_id])
        rows.append({"model": r.model_id.split("/")[1][:10], "t5_zero": float(r.t5 == 0),
                     "m_t5": fv.phi(-z["t5"]), "m_ans": fv.phi(z["ansminp"]), "RT": fv4.arm_score("RT", f, z)})
    return pd.DataFrame(rows)


def main() -> int:
    tr = pd.read_csv(WORK / "features" / "train_e4.csv")
    ho = pd.read_csv(WORK / "features" / "heldout_e4.csv")
    for name, d in (("train (37)", tr), ("held-out Meghna (78)", ho)):
        m = members(d)
        print(f"--- {name}")
        print(m.groupby("model").agg(n=("RT", "size"), t5_zero=("t5_zero", "mean"), m_t5_mean=("m_t5", "mean"),
                                     m_t5_sd=("m_t5", "std"), m_ans_mean=("m_ans", "mean"), m_ans_sd=("m_ans", "std"),
                                     RT_mean=("RT", "mean")).round(3).to_string())
    print("--- T5 member value at t5 = 0 per model (the value most cases get):")
    for mid, n in NORMS.items():
        z0 = fv.zscore(0.0, n["t5"]["mean"], n["t5"]["std"])
        print(f"  {mid.split('/')[1][:12]:12s} t5 mean {n['t5']['mean']:.3f} sd {n['t5']['std']:.3f} -> Phi(-z) = {fv.phi(-z0):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
