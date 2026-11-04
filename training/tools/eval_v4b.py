#!/usr/bin/env python3
"""small-v4 = RA refit on train + Meghna's clean lab (prereg-v4 amendment A1). **Agent: Siddhant's agent**. CPU, $0.

Rows: 37 train-main-v2 E1 rows (34 labelled; groups = family_id) + 78 held-out E1 rows (RUN-S-063; 57 labelled
from MEGHNA_WORK/experiments/03-label-lab/labels.csv; groups = problem_id). Normalizers: prereg-sub2 §3.4 rule
(build_train_e1_features.compute_normalizers) on all 115 rows, label-free; Olmo has train rows only.
τ: prereg_eval.choose_tau / tau_full over LOFO folds (one group held out), normalizers recomputed per fold.
Reported: pooled LOFO pb-acc / cb / AUROC (between- and within-problem on the clean lab), per source, and the
frozen small-v2 RA rule scored on the same rows for reference.

  .venv\\Scripts\\python.exe SIDDHANT_WORK/tools/eval_v4b.py
Writes experiments/RUN-S-066/{results.json,oof_predictions.csv}, experiments/V4-FINAL/{constants.json,decision.json}.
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
ROOT = WORK.parent
for p in (WORK / "tools", WORK / "v2"):
    sys.path.insert(0, str(p))
import build_train_e1_features as bte  # noqa: E402
import features_v2 as fv  # noqa: E402
import prereg_eval as pe  # noqa: E402
import train_e1_eval as te  # noqa: E402

cvb, RANK = pe.cvb, pe.RANK
SUB2 = WORK / "experiments" / "PREREG-SUB2" / "constants.json"
LABELS = ROOT / "MEGHNA_WORK" / "experiments" / "03-label-lab" / "labels.csv"
OUT_RUN = WORK / "experiments" / "RUN-S-066"
OUT_DEC = WORK / "experiments" / "V4-FINAL"


def ra_scores(df: pd.DataFrame, nm: dict) -> np.ndarray:
    out = np.zeros(len(df))
    for i, r in enumerate(df.itertuples(index=False)):
        f = {"agree": r.agree, "wait": r.wait, "ansminp": r.ansminp, "tailconf": r.tailconf}
        out[i] = fv.arm_score("RA", f, fv.z_feats(f, nm[r.model_id]))
    return out


def table() -> pd.DataFrame:
    tr, _ = te.load_table()
    tr = tr.assign(source="train-main-v2", group=tr["family_id"],
                   y=tr["is_robust"].map(lambda v: None if pd.isna(v) else int(bool(v))))
    hf = pd.read_csv(WORK / "features" / "heldout_e4.csv")
    lab = pd.read_csv(LABELS).rename(columns={"model": "model_id"})[["problem_id", "model_id", "label"]]
    h = hf.merge(lab, on=["problem_id", "model_id"], how="left")
    h = h.assign(source="clean-lab", group=h["problem_id"], problem_hash=h["problem_id"],
                 y=h["label"].map({"robust": 1, "spurious": 0}))
    cols = ["model_id", "source", "group", "problem_hash", "agree", "wait", "ansminp", "tailconf", "y"]
    return pd.concat([tr[cols], h[cols]], ignore_index=True)


def main() -> int:
    df = table()
    lab = df["y"].notna().to_numpy()
    li = np.flatnonzero(lab)
    y = df.loc[lab, "y"].astype(int).to_numpy()
    groups = df.loc[lab, "group"].astype(str).to_numpy()
    splits = cvb.make_splits(groups, 0, 0)
    g_all = df["group"].astype(str).to_numpy()
    fold_scores = [ra_scores(df, bte.compute_normalizers(df, g_all != groups[t][0])) for _, t in splits]
    pred, oof, taus = te.lofo(df, "RA", li, y, groups, splits, fold_scores, "mid")
    tau = pe.tau_full(taus)
    norms = bte.compute_normalizers(df)
    full = ra_scores(df, norms)
    sub2 = json.loads(SUB2.read_text(encoding="utf-8"))
    frozen = ra_scores(df, sub2["normalizers"]["trace"])
    m = cvb.metrics(y, pred, groups)
    m["class_balanced_pb_acc"] = pe.cb_pb(y, pred, cvb.pb_weights(y, groups))
    m["auroc"] = pe.auroc(y, oof)
    src = df.loc[lab, "source"].to_numpy()
    per_src = {}
    for s in ("train-main-v2", "clean-lab"):
        k = src == s
        per_src[s] = {"n": int(k.sum()), "acc": float((pred[k] == y[k]).mean()), "auroc_oof": pe.auroc(y[k], oof[k]),
                      "cb_acc": float(0.5 * ((pred[k][y[k] == 1] == 1).mean() + (pred[k][y[k] == 0] == 0).mean())),
                      "always_true_acc": float(y[k].mean())}
    print(f"{len(y)} labelled rows ({int(y.sum())} robust), {len(np.unique(groups))} groups; tau {tau:.4f} "
          f"(small-v2 tau {sub2['tau']['RA']:.4f})")
    print(f"LOFO pooled: pb {m[RANK]:.3f} cb {m['class_balanced_pb_acc']:.3f} acc {m['accuracy']:.3f} auroc {m['auroc']:.3f}")
    for s, v in per_src.items():
        print(f"  {s:14s} n {v['n']:2d} acc {v['acc']:.3f} cb {v['cb_acc']:.3f} auroc_oof {v['auroc_oof']:.3f} "
              f"(always-true {v['always_true_acc']:.3f})")
    print("per-model mean of the refit RA score on all 115 rows (offset check):",
          {mm.split('/')[1][:8]: round(float(full[(df['model_id'] == mm).to_numpy()].mean()), 3) for mm in bte.SMALL_MODELS})
    print("normalizers refit vs frozen (mean wait / ansminp):")
    for mm in bte.SMALL_MODELS:
        a, b = norms[mm], sub2["normalizers"]["trace"][mm]
        print(f"  {mm.split('/')[1][:10]:10s} wait {b['wait']['mean']:.3f}->{a['wait']['mean']:.3f} (n {a['wait']['n']}) "
              f"ansminp {b['ansminp']['mean']:.3f}->{a['ansminp']['mean']:.3f}")
    agree_full = float(np.mean((full[li] >= tau) == (frozen[li] >= sub2["tau"]["RA"])))
    print(f"refit vs frozen RA agreement on the 91 labelled rows: {agree_full:.3f}")
    created = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    OUT_RUN.mkdir(parents=True, exist_ok=True)
    res = {"schema_version": 1, "exp_id": "RUN-S-066", "created": created, "agent": "Siddhant's agent",
           "description": "small-v4 = RA (small-v2 rule) refit: §3.4 normalizers on train + clean-lab E1 rows, tau by "
                          "prereg-sub2 §4 on 34 + 57 labelled rows, LOFO by family/problem (prereg-v4 A1)",
           "tags": ["small-track", "prereg-v4-A1", "E1", "RA-refit"],
           "n_rows": int(len(y)), "label_positive_rate": float(y.mean()), "metrics": m, "per_source": per_src,
           "model": {"arm": "RA", "tau_full": tau, "fold_taus": taus},
           "controls": {"always_true": {RANK: pe.pb(y, np.ones_like(y), groups)}},
           "best_control": {"name": "always_true", RANK: pe.pb(y, np.ones_like(y), groups)},
           "agreement_with_frozen_RA": agree_full,
           "gate": {"passed": False, "note": "no gate; refit after confirmation per Meghna's submission path"}}
    (OUT_RUN / "results.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8", newline="\n")
    pd.DataFrame({"source": src, "group": groups, "y": y, "score": oof, "pred": pred}).to_csv(
        OUT_RUN / "oof_predictions.csv", index=False, lineterminator="\n")
    OUT_DEC.mkdir(parents=True, exist_ok=True)
    consts = {"schema": "small-v4 constants v1", "created": created, "arm": "RA", "tau": tau, "k_eval": 4,
              "cap_eval": 4096, "normalizers": {"trace": norms},
              "fit_rows": {"train-main-v2": 37, "clean-lab": 78}, "prereg": "preregistration-v4.md amendment A1"}
    (OUT_DEC / "constants.json").write_text(json.dumps(consts, indent=2, default=float), encoding="utf-8", newline="\n")
    dec = {"schema": "small-v4 decision v1", "created": created, "ship": "RA-refit", "tau": tau,
           "constants_sha256": hashlib.sha256((OUT_DEC / "constants.json").read_bytes()).hexdigest(),
           "rejected": {"RT": "T5 member is a per-model constant at the 4k window (offset rule, lesson 2026-10-12)",
                        "RAT": "same"},
           "evidence": {"heldout_RA_frozen": "AUROC 0.627 [0.46, 0.77], WPA 0.714 on 7 problems (RUN-S-063..065)",
                        "lofo_pooled": {k: m[k] for k in (RANK, "class_balanced_pb_acc", "accuracy", "auroc")}}}
    (OUT_DEC / "decision.json").write_text(json.dumps(dec, indent=2, default=float), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
