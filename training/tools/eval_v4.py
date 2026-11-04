#!/usr/bin/env python3
"""small-v4 scoring exactly as prereg-v4: train LOFO (§4), held-out confirmation (§5), decision (§6).

**Agent: Siddhant's agent.** CPU, $0. Train: 34 labelled small rows (features/train_e4.csv = train_e1 + t5),
LOFO by family, §3.4 normalizers recomputed per fold, τ by prereg_eval.choose_tau / tau_full. Held-out:
Meghna's labels (MEGHNA_WORK/experiments/03-label-lab/labels.csv) joined with features/heldout_e4.csv
(RUN-S-063); τ and normalizers frozen from train; used once.

  .venv\\Scripts\\python.exe SIDDHANT_WORK/tools/eval_v4.py [--permutations 2000]
Writes experiments/RUN-S-064 (RT), RUN-S-065 (RAT), experiments/PREREG-V4/constants.json and
experiments/V4-DECISION/decision.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path(__file__).resolve().parents[1]
ROOT = WORK.parent
for p in (WORK / "tools", WORK / "v2", WORK / "v4"):
    sys.path.insert(0, str(p))
import build_train_e1_features as bte  # noqa: E402
import features_v4 as fv4  # noqa: E402
import prereg_eval as pe  # noqa: E402
import train_e1_eval as te  # noqa: E402

cvb, RANK = pe.cvb, pe.RANK
PDIR = WORK / "experiments" / "PREREG-V4"
DDIR = WORK / "experiments" / "V4-DECISION"
PREREG = WORK / "preregistration-v4.md"
RUN_IDS = {"RT": "RUN-S-064", "RAT": "RUN-S-065"}
SUB2 = WORK / "experiments" / "PREREG-SUB2" / "constants.json"
LABELS = ROOT / "MEGHNA_WORK" / "experiments" / "03-label-lab" / "labels.csv"
SMALL = list(bte.SMALL_MODELS)
AGENT = "Siddhant's agent"


def check_prereg() -> str:
    frozen = PDIR / "preregistration-v4.frozen.md"
    exp = (PDIR / "preregistration-v4.frozen.sha256").read_text(encoding="utf-8").split()[0]
    data = frozen.read_bytes()
    if hashlib.sha256(data).hexdigest() != exp:
        raise SystemExit("frozen prereg-v4 changed")
    if not PREREG.read_bytes().replace(b"\r\n", b"\n").startswith(data.replace(b"\r\n", b"\n")):
        raise SystemExit("live preregistration-v4.md does not start with the frozen snapshot")
    return exp


def norms(df: pd.DataFrame, use=None) -> dict:
    """prereg-sub2 §3.4 rule for wait, ansminp, t5."""
    use = np.ones(len(df), dtype=bool) if use is None else np.asarray(use, dtype=bool)
    out = {m: {} for m in SMALL}
    for f in fv4.FEATURES:
        ss, nn, per = 0.0, 0, {}
        for m in SMALL:
            x = df.loc[use & (df["model_id"] == m).to_numpy(), f].to_numpy(dtype=float)
            x = x[np.isfinite(x)]
            mu = float(x.mean()) if len(x) else float("nan")
            per[m] = (mu, float(x.std(ddof=0)) if len(x) else float("nan"), len(x))
            if len(x):
                ss += float(((x - mu) ** 2).sum())
                nn += len(x)
        pooled = math.sqrt(ss / nn) if nn else float("nan")
        for m, (mu, sd, n) in per.items():
            own = n >= bte.MIN_ROWS_OWN_STD
            out[m][f] = {"mean": mu, "std": sd if own else pooled, "n": n,
                         "std_rule": "own" if own else "pooled_within_model"}
    return out


def score_rows(df: pd.DataFrame, arm: str, nm: dict) -> np.ndarray:
    out = np.zeros(len(df))
    for i, r in enumerate(df.itertuples(index=False)):
        feats = {"wait": r.wait, "ansminp": r.ansminp, "t5": r.t5}
        out[i] = fv4.arm_score(arm, feats, fv4.z_all(feats, nm[r.model_id]))
    return out


def train_eval(df, arm, base, perms) -> dict:
    lab_idx, y, groups, splits = base["lab_idx"], base["y"], base["groups"], base["splits"]
    fam = df["family_id"].to_numpy()
    fold_scores = [score_rows(df, arm, norms(df, fam != groups[te_][0])) for _, te_ in splits]
    pred, oof, taus = te.lofo(df, arm, lab_idx, y, groups, splits, fold_scores, "mid")
    tau = pe.tau_full(taus)
    m = cvb.metrics(y, pred, groups)
    m["class_balanced_pb_acc"] = pe.cb_pb(y, pred, cvb.pb_weights(y, groups))
    m["auroc"] = pe.auroc(y, oof)
    rng = np.random.default_rng(1)
    hits = 0
    for _ in range(perms):
        yp = rng.permutation(y)
        p2, _, _ = te.lofo(df, arm, lab_idx, yp, groups, splits, fold_scores, "mid")
        hits += pe.pb(yp, p2, groups) >= m[RANK] - 1e-12
    text = df["problem_hash"].to_numpy()
    pm_pred, _, _ = te.lofo(df, arm, lab_idx, y, groups, splits, [pe.problem_mean(s, text) for s in fold_scores], "mid")
    return {"metrics": m, "tau": tau, "fold_taus": taus, "perm_p": (hits + 1) / (perms + 1),
            "problem_mean_pb": pe.pb(y, pm_pred, groups), "oof": oof, "pred": pred,
            "ci": {**cvb.cluster_bootstrap(y, pred, groups, 1000, 0), "auroc": pe.auroc_ci(y, oof, groups, 1000, 0)}}


def heldout_metrics(h: pd.DataFrame, score: np.ndarray, tau: float) -> dict:
    y = (h["label"] == "robust").to_numpy().astype(int)
    pred = (score >= tau).astype(int)
    tpr = float((pred[y == 1] == 1).mean()) if (y == 1).any() else float("nan")
    tnr = float((pred[y == 0] == 0).mean()) if (y == 0).any() else float("nan")
    pairs, correct = 0, 0.0
    per_prob = []
    for pid, g in h.assign(s=score, y=y).groupby("problem_id"):
        R, S = g[g.y == 1].s.to_numpy(), g[g.y == 0].s.to_numpy()
        if len(R) and len(S):
            c = [(1.0 if r > s else 0.5 if r == s else 0.0) for r in R for s in S]
            per_prob.append(float(np.mean(c)))
            pairs += len(c)
    rng = np.random.default_rng(1234)
    probs = h["problem_id"].unique()
    boot = []
    for _ in range(2000):
        pick = rng.choice(probs, len(probs), replace=True)
        idx = np.concatenate([np.flatnonzero(h["problem_id"].to_numpy() == p) for p in pick])
        if len(np.unique(y[idx])) > 1:
            boot.append(pe.auroc(y[idx], score[idx]))
    return {"n": int(len(y)), "n_robust": int(y.sum()), "auroc": pe.auroc(y, score),
            "auroc_ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))] if boot else None,
            "cb_acc": 0.5 * (tpr + tnr), "tpr": tpr, "tnr": tnr, "acc": float((pred == y).mean()),
            "always_true_acc": float(y.mean()),
            "pred_true_share_by_model": {m: float(pred[(h["model_id"] == m).to_numpy()].mean())
                                         for m in sorted(h["model_id"].unique())},
            "wpa": float(np.mean(per_prob)) if per_prob else None, "wpa_problems": len(per_prob), "wpa_pairs": pairs}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--permutations", type=int, default=2000)
    a = ap.parse_args()
    sha = check_prereg()
    df, _ = te.load_table()
    e4 = pd.read_csv(WORK / "features" / "train_e4.csv")[["row_idx", "t5"]]
    df = df.merge(e4, on="row_idx", how="left").sort_values("row_idx").reset_index(drop=True)
    labelled = df["is_robust"].notna().to_numpy()
    lab_idx = np.flatnonzero(labelled)
    y = df.loc[labelled, "is_robust"].astype(bool).astype(int).to_numpy()
    groups = df.loc[labelled, "family_id"].to_numpy()
    base = {"lab_idx": lab_idx, "y": y, "groups": groups, "splits": cvb.make_splits(groups, 0, 0)}
    full_norms = norms(df)
    sub2 = json.loads(SUB2.read_text(encoding="utf-8"))
    # parity: wait / ansminp normalizers equal the frozen Sub2 ones
    for m in SMALL:
        for f in ("wait", "ansminp"):
            assert abs(full_norms[m][f]["mean"] - sub2["normalizers"]["trace"][m][f]["mean"]) < 1e-9, (m, f)
    tr = {}
    for arm in fv4.ARMS + fv4.REPORT_ARMS:
        tr[arm] = train_eval(df, arm, base, a.permutations if arm in fv4.ARMS else 200)
    holm = pe.holm({k: tr[k]["perm_p"] for k in fv4.ARMS})
    # ---- held-out confirmation (used once)
    lab = pd.read_csv(LABELS).rename(columns={"model": "model_id"})
    hf = pd.read_csv(WORK / "features" / "heldout_e4.csv")
    h = lab[lab["label"].isin(["robust", "spurious"])].merge(hf, on=["problem_id", "model_id"], how="inner")
    if len(h) < 50:
        raise SystemExit(f"held-out join has only {len(h)} labelled rows")
    s2 = sub2["normalizers"]["trace"]
    ra_norm = {m: {"wait": s2[m]["wait"], "ansminp": s2[m]["ansminp"], "t5": {"mean": 0.0, "std": 1.0}} for m in SMALL}
    ho = {"RA": heldout_metrics(h, score_rows(h, "RA", ra_norm), float(sub2["tau"]["RA"]))}  # frozen small-v2 rule
    for arm in fv4.ARMS + fv4.REPORT_ARMS:
        ho[arm] = heldout_metrics(h, score_rows(h, arm, full_norms), tr[arm]["tau"])
    # ---- decision (§6)
    walk, ship = [], None
    for arm in fv4.ARMS:
        t = tr[arm]["metrics"]
        elig = t["class_balanced_pb_acc"] > 0.5 and (t["auroc"] or 0) > 0.5
        b = ho[arm]["auroc"] >= ho["RA"]["auroc"]
        c = ho[arm]["cb_acc"] >= ho["RA"]["cb_acc"]
        walk.append({"arm": arm, "eligible_train": bool(elig), "heldout_auroc_ge_RA": bool(b), "heldout_cb_ge_RA": bool(c)})
        if ship is None and elig and b and c:
            ship = arm
    created = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    for arm in fv4.ARMS:
        r = tr[arm]
        out = WORK / "experiments" / RUN_IDS[arm]
        out.mkdir(parents=True, exist_ok=True)
        res = {"schema_version": 1, "exp_id": RUN_IDS[arm], "created": created, "agent": AGENT,
               "description": f"prereg-v4 arm {arm} at E1 (K4, cap 4096) incl. T5; LOFO by family on 34 small train rows; "
                              f"held-out confirmation on Meghna's clean lab",
               "tags": ["small-track", "prereg-v4", "E1", "T5", "between-problem-only"],
               "n_rows": int(len(y)), "label_positive_rate": float(y.mean()),
               "model": {"arm": arm, "tau_full": r["tau"], "fold_taus": r["fold_taus"]},
               "metrics": r["metrics"], "ci": r["ci"], "permutation_p": r["perm_p"], "permutation_p_holm": holm[arm],
               "problem_mean_control": {RANK: r["problem_mean_pb"]},
               "controls": {"always_true": {RANK: pe.pb(y, np.ones_like(y), groups)}},
               "best_control": {"name": "always_true", RANK: pe.pb(y, np.ones_like(y), groups)},
               "heldout_confirmation": ho[arm], "heldout_RA": ho["RA"],
               "wpa": {"wpa": ho[arm]["wpa"], "n_pairs": ho[arm]["wpa_pairs"], "status": "held-out clean lab, descriptive"},
               "gate": {"passed": ship == arm, "note": "prereg-v4 §6 decision"}, "prereg": {"frozen_sha256": sha}}
        (out / "results.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8", newline="\n")
        pd.DataFrame({"row_idx": lab_idx, "family_id": groups, "is_robust": y, "score": r["oof"], "pred": r["pred"]}
                     ).to_csv(out / "oof_predictions.csv", index=False, lineterminator="\n")
    consts = {"schema": "prereg-v4 constants v1", "created": created, "prereg_frozen_sha256": sha,
              "k_eval": 4, "cap_eval": 4096, "tau": {a_: tr[a_]["tau"] for a_ in fv4.ARMS + fv4.REPORT_ARMS},
              "tau_RA": float(sub2["tau"]["RA"]), "normalizers": full_norms}
    PDIR.mkdir(parents=True, exist_ok=True)
    (PDIR / "constants.json").write_text(json.dumps(consts, indent=2, default=float), encoding="utf-8", newline="\n")
    dec = {"schema": "v4 decision v1", "created": created, "agent": AGENT, "prereg_sha256": sha,
           "constants_sha256": hashlib.sha256((PDIR / "constants.json").read_bytes()).hexdigest(),
           "ship": ship, "tau": tr[ship]["tau"] if ship else None, "walk": walk,
           "train": {k: {kk: tr[k]["metrics"][kk] for kk in (RANK, "class_balanced_pb_acc", "auroc")} | {"tau": tr[k]["tau"],
                     "perm_p": tr[k]["perm_p"], "holm": holm.get(k)} for k in tr},
           "heldout": ho, "n_heldout_rows": int(len(h))}
    DDIR.mkdir(parents=True, exist_ok=True)
    (DDIR / "decision.json").write_text(json.dumps(dec, indent=2, default=float), encoding="utf-8", newline="\n")
    print(f"prereg-v4 {sha[:12]}; train 34 rows; held-out {len(h)} labelled rows ({int(h.label.eq('robust').sum())} robust)")
    for k in ["RA"] + list(fv4.ARMS) + list(fv4.REPORT_ARMS):
        t = tr.get(k, {}).get("metrics") if k in tr else None
        hh = ho[k]
        ts = (f"train pb {t[RANK]:.3f} cb {t['class_balanced_pb_acc']:.3f} auroc {t['auroc']:.3f} tau {tr[k]['tau']:.4f}"
              if t else "train (RUN-S-036) pb 0.798 cb 0.781 auroc 0.658")
        print(f"{k:4s} {ts} | held-out auroc {hh['auroc']:.3f} {hh['auroc_ci']} cb {hh['cb_acc']:.3f} acc {hh['acc']:.3f} "
              f"(always-true {hh['always_true_acc']:.3f}) wpa {hh['wpa']} ({hh['wpa_problems']} probs) "
              f"predT {hh['pred_true_share_by_model']}")
    print(f"decision: ship {ship}; walk {walk}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
