#!/usr/bin/env python3
"""Train-side scoring of the 5 Submission-2 arms at E1 + frozen constants (prereg-sub2 §4; plan item 5).

**Agent: Siddhant's agent** (workflow wf_bcbbc4157bedbf64). CPU, $0. Post-freeze, before any lab label.
Never opens `SIDDHANT_WORK/data/lab-v1/` (asserted below).

On the 34 labelled small train rows: leave one family out (19 folds). In each training fold the
§3.4 trace normalizers are recomputed without the held-out family (label-free, all 37 rows), τ is
chosen by `prereg_eval.choose_tau` (problem-weighted class-balanced accuracy, midpoint grid, ties ->
median); shipped τ = `prereg_eval.tau_full` of the fold τs with the full-data normalizers.
Arms in registration order (RUN IDs): X-ansminp RUN-S-034, X-wait RUN-S-035, RA RUN-S-036,
AGT RUN-S-037, B1- RUN-S-038. Report-only: C4 (agreement, agreement grid; τ stored, no RUN ID).

Run from the repo root:
  .venv\\Scripts\\python.exe SIDDHANT_WORK/tools/train_e1_eval.py [--permutations 2000]
Writes SIDDHANT_WORK/experiments/<RUN>/{results.json,oof_predictions.csv} and
SIDDHANT_WORK/experiments/PREREG-SUB2/constants.json.
"""
from __future__ import annotations

import argparse
import builtins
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
import build_train_e1_features as bte  # noqa: E402
import features_v2 as fv  # noqa: E402
import prereg_eval as pe  # noqa: E402

cvb = pe.cvb
RANK = pe.RANK
PREREG = WORK / "preregistration-sub2.md"
PDIR = WORK / "experiments" / "PREREG-SUB2"
LAB_DIR = (WORK / "data" / "lab-v1").resolve()
RUN_IDS = {"X-ansminp": "RUN-S-034", "X-wait": "RUN-S-035", "RA": "RUN-S-036", "AGT": "RUN-S-037", "B1-": "RUN-S-038"}
REG_ORDER = list(fv.ARMS)
SMALL = list(bte.SMALL_MODELS)
AGENT = "Siddhant's agent"


def _guard_lab_reads() -> None:
    """Refuse any open() under data/lab-v1/ (labels must not exist or be read here)."""
    real_open = builtins.open

    def guarded(file, *a, **k):
        try:
            p = Path(file).resolve()
        except TypeError:
            return real_open(file, *a, **k)
        if str(p).startswith(str(LAB_DIR)):
            raise RuntimeError(f"train_e1_eval must not read lab files: {p}")
        return real_open(file, *a, **k)
    builtins.open = guarded


def check_prereg() -> str:
    frozen = PDIR / "preregistration-sub2.frozen.md"
    expected = (PDIR / "preregistration-sub2.frozen.sha256").read_text(encoding="utf-8").split()[0].lower()
    data = frozen.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise SystemExit(f"frozen prereg-sub2 changed: {actual} != {expected}")
    live = PREREG.read_bytes().replace(b"\r\n", b"\n")
    if not live.startswith(data.replace(b"\r\n", b"\n")):
        raise SystemExit("live preregistration-sub2.md does not start with the frozen snapshot")
    return actual


def load_table() -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(WORK / "features" / "train_e1.csv")
    raw = [json.loads(l) for l in (WORK / "data" / "train-main-v2" / "rows_small.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    lab = pd.DataFrame([{"row_idx": i, "is_robust": r["is_robust"], "max_drop": r["max_drop"], "problem": r["problem"],
                         "reasoning_effort": r.get("reasoning_effort", "default")} for i, r in enumerate(raw)])
    df = df.merge(lab, on="row_idx", how="left").sort_values("row_idx").reset_index(drop=True)
    assert len(df) == 37
    prefill, _ = pe.load_prefill()
    zmat = pd.DataFrame({m: pd.Series(prefill[m]["min20"]) for m in SMALL})
    centred = zmat.sub(zmat.mean(axis=1), axis=0)
    df["b1_centred"] = [float(centred.loc[h, m]) for h, m in zip(df["problem_hash"], df["model_id"])]
    norms = json.loads((PDIR / "normalizers.json").read_text(encoding="utf-8"))
    return df, norms


def scores(df: pd.DataFrame, arm: str, trace_norms: dict) -> np.ndarray:
    out = np.zeros(len(df))
    for i, r in enumerate(df.itertuples(index=False)):
        feats = {"agree": r.agree, "wait": r.wait, "ansminp": r.ansminp, "tailconf": r.tailconf}
        if arm == "C4":
            out[i] = r.agree
            continue
        z = fv.z_feats(feats, trace_norms[r.model_id])
        out[i] = fv.arm_score(arm, feats, z, r.b1_centred)
    return out


def lofo(df, arm, lab_idx, y, groups, splits, fold_scores, grid):
    pred = np.zeros(len(y), dtype=int)
    oof = np.zeros(len(y))
    taus = []
    for f, (tr, te) in enumerate(splits):
        s = fold_scores[f][lab_idx]
        tau = pe.choose_tau(s[tr], y[tr], groups[tr], grid)
        taus.append(tau)
        pred[te] = (s[te] >= tau).astype(int)
        oof[te] = s[te]
    return pred, oof, taus


def evaluate(df, arm, args, base) -> dict:
    t0 = time.time()
    lab_idx, y, groups, splits = base["lab_idx"], base["y"], base["groups"], base["splits"]
    grid = "agree" if arm == "C4" else "mid"
    fam_all = df["family_id"].to_numpy()
    fold_scores = []
    for _, te in splits:
        held = groups[te][0]
        fold_scores.append(scores(df, arm, bte.compute_normalizers(df, fam_all != held)))
    pred, oof, taus = lofo(df, arm, lab_idx, y, groups, splits, fold_scores, grid)
    tau = pe.tau_full(taus)
    m = cvb.metrics(y, pred, groups)
    w = cvb.pb_weights(y, groups)
    m["class_balanced_pb_acc"] = pe.cb_pb(y, pred, w)
    m["auroc"] = pe.auroc(y, oof)
    rng = np.random.default_rng(1)
    hits = 0
    for _ in range(args.permutations):
        yp = rng.permutation(y)
        p2, _, _ = lofo(df, arm, lab_idx, yp, groups, splits, fold_scores, grid)
        hits += pe.pb(yp, p2, groups) >= m[RANK] - 1e-12
    perm_p = (hits + 1) / (args.permutations + 1)
    rng = np.random.default_rng(2)
    uniq, inv = np.unique(groups, return_inverse=True)
    rl = []
    for _ in range(args.rlpp_draws):
        yr = (rng.random(len(uniq)) < y.mean()).astype(int)[inv]
        p2, _, _ = lofo(df, arm, lab_idx, yr, groups, splits, fold_scores, grid)
        rl.append(pe.pb(yr, p2, groups))
    text = df["problem_hash"].to_numpy()
    pm_scores = [pe.problem_mean(s, text) for s in fold_scores]
    pm_pred, _, _ = lofo(df, arm, lab_idx, y, groups, splits, pm_scores, grid)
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
    res = {
        "schema_version": 1, "exp_id": RUN_IDS.get(arm, f"C4-report-only"),
        "created": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), "agent": AGENT,
        "description": f"Sub2 arm {arm} at E1 (K=4, cap 4096) on small train; sign {fv.SIGNS.get(arm, 1):+d}; "
                       f"fixed-sign global tau, LOFO by family; between-problem evidence only (0 small pairs)",
        "tags": ["small-track", "prereg-sub2", "E1", "between-problem-only"],
        "features_file": "SIDDHANT_WORK/features/train_e1.csv",
        "features_sha256": base["features_sha256"],
        "n_rows": int(len(y)), "n_problems": int(len(uniq)), "n_dropped_unlabeled": int(37 - len(y)),
        "label_positive_rate": float(y.mean()),
        "cv": {"scheme": "leave-one-family-out", "n_splits": len(splits), "grouping": "family_id",
               "normalizers": "§3.4 recomputed without the held-out family (label-free, 37 rows)"},
        "model": {"kind": "prereg-sub2 fixed-sign threshold", "arm": arm, "grid": grid, "tau_full": tau, "fold_taus": taus},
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
                             "predicted_robust_rate_37": float(np.mean(full >= tau))},
        "evidence_label": "between-problem evidence only (0 small pairs)",
        "gate": {"passed": False, "note": "train is not a gate for Sub2; G2 input only (prereg-sub2 §4)"},
        "prereg": {"frozen_sha256": base["prereg_sha"]},
    }
    res["_oof"] = pd.DataFrame({"row_idx": lab_idx, "family_id": groups, "model_id": model_ids, "is_robust": y,
                                "score": oof, "pred": pred})
    res["runtime_seconds"] = round(time.time() - t0, 2)
    return res


def g2_order(train: dict) -> list[str]:
    elig = [a for a in REG_ORDER if train[a]["class_balanced_pb_acc"] > 0.50 and (train[a]["auroc"] or 0) > 0.50]
    # sort by pb-acc desc; ties |Δ| < 1e-9 -> registration order (stable sort on rounded value)
    return sorted(elig, key=lambda a: (-round(train[a][RANK], 9), REG_ORDER.index(a)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--permutations", type=int, default=2000)
    ap.add_argument("--rlpp-draws", type=int, default=200)
    args = ap.parse_args()
    _guard_lab_reads()
    sha = check_prereg()
    df, norms = load_table()
    labelled = df["is_robust"].notna().to_numpy()
    lab_idx = np.flatnonzero(labelled)
    y = df.loc[labelled, "is_robust"].astype(bool).astype(int).to_numpy()
    groups = df.loc[labelled, "family_id"].to_numpy()
    splits = cvb.make_splits(groups, 0, 0)
    texts = df.loc[labelled, "problem"].to_numpy()
    controls = {"always_true": {RANK: pe.pb(y, np.ones_like(y), groups)},
                "problem_text_tfidf_len": {RANK: pe.pb(y, pe.control_problem_text_len(texts, y, splits), groups)}}
    base = {"lab_idx": lab_idx, "y": y, "groups": groups, "splits": splits, "controls": controls, "norms": norms,
            "prereg_sha": sha, "features_sha256": hashlib.sha256((WORK / "features" / "train_e1.csv").read_bytes()).hexdigest()}
    print(f"{len(y)} labelled rows, {len(np.unique(groups))} families, {len(splits)} folds; prereg {sha[:12]}")
    results = {}
    for arm in REG_ORDER + ["C4"]:
        res = evaluate(df, arm, args, base)
        results[arm] = res
    holm = pe.holm({a: results[a]["permutation_p"] for a in REG_ORDER})
    for arm in REG_ORDER:
        res = results[arm]
        res["permutation_p_holm"] = holm[arm]
        out = WORK / "experiments" / res["exp_id"]
        out.mkdir(parents=True, exist_ok=True)
        res.pop("_oof").to_csv(out / "oof_predictions.csv", index=False, lineterminator="\n")
        (out / "results.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8", newline="\n")
    results["C4"].pop("_oof")
    train = {a: {RANK: results[a]["metrics"][RANK], "class_balanced_pb_acc": results[a]["metrics"]["class_balanced_pb_acc"],
                 "accuracy": results[a]["metrics"]["accuracy"], "auroc": results[a]["metrics"]["auroc"],
                 "auroc_ci": results[a]["ci"]["auroc"], "permutation_p": results[a]["permutation_p"],
                 "permutation_p_holm": results[a].get("permutation_p_holm"), "run_id": results[a]["exp_id"]}
             for a in REG_ORDER + ["C4"]}
    consts = {"schema": "prereg-sub2 constants v1", "created": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
              "agent": AGENT, "prereg_frozen_sha256": sha, "k_eval": fv.K_EVAL, "cap_eval": fv.CAP_EVAL,
              "tail_n": fv.TAIL_N, "signs": fv.SIGNS, "registration_order": REG_ORDER,
              "tau": {a: results[a]["model"]["tau_full"] for a in REG_ORDER + ["C4"]},
              "normalizers": norms, "train": train, "g2_candidate_order": g2_order(train), "run_ids": RUN_IDS,
              "features_sha256": base["features_sha256"]}
    (PDIR / "constants.json").write_text(json.dumps(consts, indent=2, default=float), encoding="utf-8", newline="\n")
    for a in REG_ORDER + ["C4"]:
        t = train[a]
        print(f"{a:10s} {t['run_id']:12s} tau={consts['tau'][a]:+.4f} pb-acc={t[RANK]:.3f} cb={t['class_balanced_pb_acc']:.3f} "
              f"acc={t['accuracy']:.3f} auroc={t['auroc']:.3f} ci={t['auroc_ci']} perm_p={t['permutation_p']:.3f} holm={t['permutation_p_holm']}")
    print(f"controls: {controls}; G2 order: {consts['g2_candidate_order']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
