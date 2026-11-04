#!/usr/bin/env python3
"""Train-side scoring of the 3 Submission-3 ensemble arms + frozen constants + decision (prereg-sub3 §4-5).

**Agent: Siddhant's agent.** CPU, $0. Same protocol as `train_e1_eval.py` (prereg-sub2 §4): 34 labelled
small train rows at E1, leave one family out (19 folds), trace normalizers recomputed without the
held-out family, tau by `prereg_eval.choose_tau`, shipped tau = `prereg_eval.tau_full`. Scores come
from `v3/features_v3.py`, the file the bundle ships as `aimo_v3_features.py`.

Arms (RUN IDs): E-RB RUN-S-051, E-RAB RUN-S-052, E-RA RUN-S-053. Reference: RA RUN-S-036.

Run from the repo root:
  .venv\\Scripts\\python.exe SIDDHANT_WORK/tools/train_e3_eval.py [--permutations 2000]
Writes SIDDHANT_WORK/experiments/<RUN>/{results.json,oof_predictions.csv},
SIDDHANT_WORK/experiments/PREREG-SUB3/constants.json and SIDDHANT_WORK/experiments/SUB3-DECISION/decision.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "tools"))
sys.path.insert(0, str(WORK / "v2"))
sys.path.insert(0, str(WORK / "v3"))
import build_train_e1_features as bte  # noqa: E402
import features_v2 as fv  # noqa: E402
import features_v3 as fv3  # noqa: E402
import prereg_eval as pe  # noqa: E402
import train_e1_eval as te  # noqa: E402

cvb = pe.cvb
RANK = pe.RANK
PREREG = WORK / "preregistration-sub3.md"
PDIR = WORK / "experiments" / "PREREG-SUB3"
DDIR = WORK / "experiments" / "SUB3-DECISION"
RUN_IDS = {"E-RB": "RUN-S-051", "E-RAB": "RUN-S-052", "E-RA": "RUN-S-053"}
REG_ORDER = list(fv3.ARMS)
SMALL = list(fv3.SMALL_MODELS)
RA_RUN = WORK / "experiments" / "RUN-S-036" / "results.json"
SUB2_CONSTANTS = WORK / "experiments" / "PREREG-SUB2" / "constants.json"
MARGIN = 0.053  # prereg-sub3 §5.2: one family of 19
LABEL = "HEDGE: between-problem train evidence only; within-problem discrimination not confirmed"
AGENT = "Siddhant's agent"


def check_prereg() -> str:
    frozen = PDIR / "preregistration-sub3.frozen.md"
    expected = (PDIR / "preregistration-sub3.frozen.sha256").read_text(encoding="utf-8").split()[0].lower()
    data = frozen.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise SystemExit(f"frozen prereg-sub3 changed: {actual} != {expected}")
    live = PREREG.read_bytes().replace(b"\r\n", b"\n")
    if not live.startswith(data.replace(b"\r\n", b"\n")):
        raise SystemExit("live preregistration-sub3.md does not start with the frozen snapshot")
    return actual


def b1_ref_stats() -> tuple[dict, dict]:
    """Per model: ref100 mean/std of min20 and the raw min20 of the 36 train texts (by problem_hash)."""
    refs, raw = {}, {}
    for mid in SMALL:
        z = np.load(WORK / "features" / "prefill_v1" / f"{pe.safe_id(mid)}.npz", allow_pickle=True)
        kind, key = z["kind"].astype(str), z["key"].astype(str)
        vals = z["min20"].astype(float)
        ref, train = kind == "ref", kind == "train"
        if ref.sum() != 100 or train.sum() != 36:
            raise SystemExit(f"{mid}: expected 100 ref + 36 train prefill items")
        refs[mid] = {"mean": float(vals[ref].mean()), "std": float(vals[ref].std(ddof=0))}
        raw[mid] = dict(zip(key[train], vals[train]))
    return refs, raw


def load_table() -> tuple[pd.DataFrame, dict, dict]:
    df, norms = te.load_table()  # train_e1.csv + labels + the prereg-sub2 b1_centred column
    refs, raw = b1_ref_stats()
    c = []
    for h, m in zip(df["problem_hash"], df["model_id"]):
        zs = {mm: fv3.b1_z(raw[mm].get(h), refs[mm]) for mm in SMALL}
        c.append(fv3.b1_centred(zs, m))
    df["b1c_v3"] = c
    # parity with the Sub2 B1 definition (pe.load_prefill z, pandas centring)
    if not np.allclose(df["b1c_v3"].to_numpy(), df["b1_centred"].to_numpy(), atol=1e-9, equal_nan=False):
        raise SystemExit("features_v3 B1 centring differs from the prereg-sub2 table")
    return df, norms, refs


def scores(df: pd.DataFrame, arm: str, trace_norms: dict) -> np.ndarray:
    out = np.zeros(len(df))
    for i, r in enumerate(df.itertuples(index=False)):
        feats = {"agree": r.agree, "wait": r.wait, "ansminp": r.ansminp, "tailconf": r.tailconf}
        z = fv.z_feats(feats, trace_norms[r.model_id])
        out[i] = fv3.ensemble_score(arm, feats, z, r.b1c_v3) if arm != "RA" else fv.arm_score("RA", feats, z)
    return out


def evaluate(df, arm, args, base) -> dict:
    t0 = time.time()
    lab_idx, y, groups, splits = base["lab_idx"], base["y"], base["groups"], base["splits"]
    fam_all = df["family_id"].to_numpy()
    fold_scores = []
    for _, tst in splits:
        held = groups[tst][0]
        fold_scores.append(scores(df, arm, bte.compute_normalizers(df, fam_all != held)))
    if not all(np.isfinite(s[lab_idx]).all() for s in fold_scores):
        raise SystemExit(f"{arm}: non-finite train scores")
    pred, oof, taus = te.lofo(df, arm, lab_idx, y, groups, splits, fold_scores, "mid")
    tau = pe.tau_full(taus)
    m = cvb.metrics(y, pred, groups)
    w = cvb.pb_weights(y, groups)
    m["class_balanced_pb_acc"] = pe.cb_pb(y, pred, w)
    m["auroc"] = pe.auroc(y, oof)
    rng = np.random.default_rng(1)
    hits = 0
    for _ in range(args.permutations):
        yp = rng.permutation(y)
        p2, _, _ = te.lofo(df, arm, lab_idx, yp, groups, splits, fold_scores, "mid")
        hits += pe.pb(yp, p2, groups) >= m[RANK] - 1e-12
    perm_p = (hits + 1) / (args.permutations + 1)
    rng = np.random.default_rng(2)
    uniq, inv = np.unique(groups, return_inverse=True)
    rl = []
    for _ in range(args.rlpp_draws):
        yr = (rng.random(len(uniq)) < y.mean()).astype(int)[inv]
        p2, _, _ = te.lofo(df, arm, lab_idx, yr, groups, splits, fold_scores, "mid")
        rl.append(pe.pb(yr, p2, groups))
    text = df["problem_hash"].to_numpy()
    pm_scores = [pe.problem_mean(s, text) for s in fold_scores]
    pm_pred, _, _ = te.lofo(df, arm, lab_idx, y, groups, splits, pm_scores, "mid")
    model_ids = df["model_id"].to_numpy()[lab_idx]
    per_model = {}
    for mid in SMALL:
        k = model_ids == mid
        yk, pk = y[k], pred[k]
        bal = float(0.5 * ((pk[yk == 1] == 1).mean() + (pk[yk == 0] == 0).mean())) if len(np.unique(yk)) > 1 else None
        per_model[mid] = {"n": int(k.sum()), "robust_rate": float(yk.mean()), "accuracy": float((pk == yk).mean()),
                          "balanced_accuracy": bal, "predicted_robust_rate": float(pk.mean())}
    controls = dict(base["controls"])
    controls["random_label_per_problem"] = {RANK: float(np.mean(rl)), "draws": args.rlpp_draws}
    best = max(((k, v[RANK]) for k, v in controls.items()), key=lambda kv: kv[1])
    full = scores(df, arm, base["norms"]["trace"])
    agree_ra = None
    if arm != "RA":
        ra_full = scores(df, "RA", base["norms"]["trace"])
        agree_ra = float(np.mean((full[lab_idx] >= tau) == (ra_full[lab_idx] >= base["tau_ra"])))
    res = {
        "schema_version": 1, "exp_id": RUN_IDS[arm],
        "created": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), "agent": AGENT,
        "description": f"Sub3 ensemble arm {arm} = mean{fv3.MEMBERS[arm]} at E1 (K=4, cap 4096) on small train; "
                       f"fixed sign +, global tau, LOFO by family; between-problem evidence only (0 small pairs)",
        "tags": ["small-track", "prereg-sub3", "E1", "ensemble", "between-problem-only"],
        "features_file": "SIDDHANT_WORK/features/train_e1.csv + features/prefill_v1",
        "features_sha256": base["features_sha256"],
        "n_rows": int(len(y)), "n_problems": int(len(uniq)), "n_dropped_unlabeled": int(len(df) - len(y)),
        "label_positive_rate": float(y.mean()),
        "cv": {"scheme": "leave-one-family-out", "n_splits": len(splits), "grouping": "family_id",
               "normalizers": "prereg-sub2 §3.4 recomputed without the held-out family; B1 ref100 (fold-independent)"},
        "model": {"kind": "prereg-sub3 equal-weight ensemble, fixed sign, global threshold", "arm": arm,
                  "members": list(fv3.MEMBERS[arm]), "grid": "mid", "tau_full": tau, "fold_taus": taus},
        "metrics": m,
        "ci": {**cvb.cluster_bootstrap(y, pred, groups, 1000, 0), "auroc": pe.auroc_ci(y, oof, groups, 1000, 0)},
        "controls": controls, "best_control": {"name": best[0], RANK: best[1]},
        "permutation_p": perm_p, "permutation_p_holm": None, "n_permutations": args.permutations,
        "random_label_per_problem": {f"{RANK}_mean": float(np.mean(rl)), "selectivity": float(m[RANK] - np.mean(rl)),
                                     "draws": args.rlpp_draws},
        "problem_mean_control": {RANK: pe.pb(y, pm_pred, groups), "accuracy": float((pm_pred == y).mean())},
        "per_config": per_model,
        "wpa": {"wpa": None, "n_pairs": 0, "status": "not estimable (0 small within-problem pairs)"},
        "full_data_scores": {"min": float(np.min(full)), "max": float(np.max(full)),
                             "predicted_robust_rate_37": float(np.mean(full >= tau)),
                             "agreement_with_RA_on_34": agree_ra},
        "evidence_label": "between-problem evidence only (0 small pairs)",
        "gate": {"passed": False, "note": "train is not a gate for Sub3; input to the prereg-sub3 §5 decision"},
        "prereg": {"frozen_sha256": base["prereg_sha"]},
    }
    res["_oof"] = pd.DataFrame({"row_idx": lab_idx, "family_id": groups, "model_id": model_ids, "is_robust": y,
                                "score": oof, "pred": pred})
    res["runtime_seconds"] = round(time.time() - t0, 2)
    return res


def decide(train: dict, ra: dict) -> dict:
    """prereg-sub3 §5: eligibility floor, non-inferiority to RA, then the registered order."""
    walk = []
    for arm in REG_ORDER:
        t = train[arm]
        elig = t["class_balanced_pb_acc"] > 0.50 and (t["auroc"] or 0) > 0.50
        noninf = (t[RANK] >= ra[RANK] - MARGIN) and (t["class_balanced_pb_acc"] >= ra["class_balanced_pb_acc"] - MARGIN)
        walk.append({"arm": arm, "eligible": bool(elig), "non_inferior": bool(noninf), RANK: t[RANK],
                     "class_balanced_pb_acc": t["class_balanced_pb_acc"], "auroc": t["auroc"]})
        if elig and noninf:
            return {"arm": arm, "rule": "§5.3 first passing arm in E-RB, E-RAB, E-RA", "walk": walk}
    return {"arm": "RA", "rule": "§5.4 no ensemble passes; RA + global budget", "walk": walk}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--permutations", type=int, default=2000)
    ap.add_argument("--rlpp-draws", type=int, default=200)
    args = ap.parse_args()
    te._guard_lab_reads()
    sha = check_prereg()
    te.check_prereg()  # the Sub2 constants this builds on are still the frozen ones
    df, norms, refs = load_table()
    sub2 = json.loads(SUB2_CONSTANTS.read_text(encoding="utf-8"))
    labelled = df["is_robust"].notna().to_numpy()
    lab_idx = np.flatnonzero(labelled)
    y = df.loc[labelled, "is_robust"].astype(bool).astype(int).to_numpy()
    groups = df.loc[labelled, "family_id"].to_numpy()
    splits = cvb.make_splits(groups, 0, 0)
    texts = df.loc[labelled, "problem"].to_numpy()
    controls = {"always_true": {RANK: pe.pb(y, np.ones_like(y), groups)},
                "problem_text_tfidf_len": {RANK: pe.pb(y, pe.control_problem_text_len(texts, y, splits), groups)}}
    feat_sha = hashlib.sha256((WORK / "features" / "train_e1.csv").read_bytes()).hexdigest()
    base = {"lab_idx": lab_idx, "y": y, "groups": groups, "splits": splits, "controls": controls, "norms": norms,
            "prereg_sha": sha, "features_sha256": feat_sha, "tau_ra": float(sub2["tau"]["RA"])}
    print(f"{len(y)} labelled rows, {len(np.unique(groups))} families, {len(splits)} folds; prereg-sub3 {sha[:12]}")
    ra_res = json.loads(RA_RUN.read_text(encoding="utf-8"))
    ra = {RANK: ra_res["metrics"][RANK], "class_balanced_pb_acc": ra_res["metrics"]["class_balanced_pb_acc"],
          "auroc": ra_res["metrics"]["auroc"], "run_id": "RUN-S-036", "tau": float(sub2["tau"]["RA"])}
    results = {arm: evaluate(df, arm, args, base) for arm in REG_ORDER}
    holm = pe.holm({a: results[a]["permutation_p"] for a in REG_ORDER})
    for arm in REG_ORDER:
        res = results[arm]
        res["permutation_p_holm"] = holm[arm]
        out = WORK / "experiments" / res["exp_id"]
        out.mkdir(parents=True, exist_ok=True)
        res.pop("_oof").to_csv(out / "oof_predictions.csv", index=False, lineterminator="\n")
        (out / "results.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8", newline="\n")
    train = {a: {RANK: results[a]["metrics"][RANK], "class_balanced_pb_acc": results[a]["metrics"]["class_balanced_pb_acc"],
                 "accuracy": results[a]["metrics"]["accuracy"], "auroc": results[a]["metrics"]["auroc"],
                 "auroc_ci": results[a]["ci"]["auroc"], "permutation_p": results[a]["permutation_p"],
                 "permutation_p_holm": results[a]["permutation_p_holm"], "run_id": results[a]["exp_id"],
                 "agreement_with_RA_on_34": results[a]["full_data_scores"]["agreement_with_RA_on_34"]}
             for a in REG_ORDER}
    dec = decide(train, ra)
    consts = {"schema": "prereg-sub3 constants v1", "created": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
              "agent": AGENT, "prereg_frozen_sha256": sha, "prereg_sub2_frozen_sha256": sub2["prereg_frozen_sha256"],
              "k_eval": fv.K_EVAL, "cap_eval": fv.CAP_EVAL, "registration_order": REG_ORDER,
              "members": {a: list(fv3.MEMBERS[a]) for a in REG_ORDER},
              "tau": {**{a: results[a]["model"]["tau_full"] for a in REG_ORDER}, "RA": ra["tau"]},
              "normalizers": {"trace": norms["trace"], "b1_min20_ref100": refs},
              "train": train, "ra_reference": ra, "run_ids": RUN_IDS, "features_sha256": feat_sha}
    PDIR.mkdir(parents=True, exist_ok=True)
    (PDIR / "constants.json").write_text(json.dumps(consts, indent=2, default=float), encoding="utf-8", newline="\n")
    const_sha = hashlib.sha256((PDIR / "constants.json").read_bytes()).hexdigest()
    decision = {"schema": "sub3 decision v1", "created": consts["created"], "agent": AGENT, "prereg_sha256": sha,
                "constants_sha256": const_sha, "arm": dec["arm"], "tau": consts["tau"][dec["arm"]],
                "tau_ra": ra["tau"], "rule": dec["rule"], "walk": dec["walk"], "label": LABEL, "mode": "trace",
                "sign": 1, "run_ids": RUN_IDS, "ra_run": "RUN-S-036"}
    DDIR.mkdir(parents=True, exist_ok=True)
    (DDIR / "decision.json").write_text(json.dumps(decision, indent=2, default=float), encoding="utf-8", newline="\n")
    print(f"{'RA':6s} RUN-S-036    tau={ra['tau']:+.4f} pb-acc={ra[RANK]:.3f} cb={ra['class_balanced_pb_acc']:.3f} auroc={ra['auroc']:.3f} (reference)")
    for a in REG_ORDER:
        t = train[a]
        print(f"{a:6s} {t['run_id']:12s} tau={consts['tau'][a]:+.4f} pb-acc={t[RANK]:.3f} cb={t['class_balanced_pb_acc']:.3f} "
              f"acc={t['accuracy']:.3f} auroc={t['auroc']:.3f} ci={t['auroc_ci']} perm_p={t['permutation_p']:.3f} "
              f"holm={t['permutation_p_holm']:.3f} agree_RA={t['agreement_with_RA_on_34']:.3f}")
    print(f"controls: {controls}")
    print(f"decision: {dec['arm']} ({dec['rule']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
