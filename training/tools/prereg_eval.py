#!/usr/bin/env python3
"""Score every pre-registered Small-track arm exactly as frozen (prereg §2, §3, amendment A3).

Siddhant's agent, workflow wf_b4f51c58891f7927, analysis step. $0 CPU.

Why not plain cv_benchmark: its main pipeline fits a logistic regression, so it learns the sign
and a probability scale per fold. The pre-registration fixes the sign, uses the raw cross-model
score and chooses ONE global threshold inside each LOPO training fold by problem-weighted
class-balanced accuracy. This script imports cv_benchmark's metric helpers (pb_weights, metrics,
cluster_bootstrap, make_splits, within_problem_pairs, within_problem_permutation_p,
control_config_prior) so the numbers stay comparable, and adds only that threshold rule.

Arms (run ids from amendment A3): C8 C4 C8-tie C2 C16 Cfull (family C, Holm over 6),
B1+ B1- B2+ B2- (family B, Holm over 4), R12 (control), X-* (exploratory, Holm over 6, report only).
R10 is deferred (no features), so it is not run.

Run from the repo root:
  uv run python SIDDHANT_WORK/tools/prereg_eval.py [--arms C8,C4] [--permutations 2000] [--overwrite]
Writes SIDDHANT_WORK/experiments/<RUN>/{results.json,oof_predictions.csv} per arm, plus
SIDDHANT_WORK/experiments/PREREG-EVAL-2026-10-10/{summary.json,holm.json}.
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
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".kiro" / "skills" / "grouped-cv-benchmark" / "scripts"))
import cv_benchmark as cvb  # noqa: E402

RANK = cvb.RANK
WORK = ROOT / "SIDDHANT_WORK"
FEATURES = WORK / "features"
EXPERIMENTS = WORK / "experiments"
PREREG_DIR = EXPERIMENTS / "PREREG-2026-10-10"
SUMMARY_DIR = EXPERIMENTS / "PREREG-EVAL-2026-10-10"
SMALL_MODELS = [
    "Qwen/Qwen3.5-4B",
    "Skywork/Skywork-OR1-Math-7B",
    "allenai/Olmo-3-7B-Think",
    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
]
WITHIN_MODEL_CHECK = ["Qwen/Qwen3.5-4B", "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "allenai/Olmo-3-7B-Think"]
AGREE_GRID = np.arange(9) / 8.0

# arm id -> spec. kind: fixed (fold-independent column), z (per-model z inside the fold),
# tie (agreement + 0.01 * in-fold z of a raw column), r12 (DiffMean control).
ARMS: dict[str, dict] = {
    "C8": dict(run="RUN-S-013", family="C", kind="fixed", col="f_agree8k", sign=1, grid="agree", role="gate-eligible, ships (L1/L4)"),
    "C4": dict(run="RUN-S-014", family="C", kind="fixed", col="f_agree4k", sign=1, grid="agree", role="gate-eligible, ships (L2/L4)"),
    "C8-tie": dict(run="RUN-S-015", family="C", kind="tie", col="f_agree8k", raw="raw_tailconf", sign=1, grid="mid", role="gate-eligible, replaces C8/C4 only if it passes and they don't"),
    "C2": dict(run="RUN-S-016", family="C", kind="fixed", col="f_agree2k", sign=1, grid="agree", role="registered, not scheduled (scored; adds to family C)"),
    "C16": dict(run="RUN-S-017", family="C", kind="fixed", col="f_agree16k", sign=1, grid="agree", role="registered, not scheduled (scored; adds to family C)"),
    "Cfull": dict(run="RUN-S-018", family="C", kind="fixed", col="f_agreefull", sign=1, grid="agree", role="registered, not scheduled; oracle only, cannot ship"),
    "B1+": dict(run="RUN-S-019", family="B", kind="fixed", col="f_b1", sign=1, grid="mid", role="gate-eligible, ships (L3)"),
    "B1-": dict(run="RUN-S-020", family="B", kind="fixed", col="f_b1", sign=-1, grid="mid", role="gate-eligible, ships (L3)"),
    "B2+": dict(run="RUN-S-021", family="B", kind="fixed", col="f_b2", sign=1, grid="mid", role="gate-eligible, ships (L3)"),
    "B2-": dict(run="RUN-S-022", family="B", kind="fixed", col="f_b2", sign=-1, grid="mid", role="gate-eligible, ships (L3)"),
    "R12": dict(run="RUN-S-023", family="R12", kind="r12", sign=1, grid="mid", role="control only, never ships"),
    "X-ansminp": dict(run="RUN-S-024", family="X", kind="z", raw="raw_ansminp", sign=1, grid="mid", role="exploratory, report only"),
    "X-deepconf": dict(run="RUN-S-025", family="X", kind="z", raw="raw_deepconf", sign=1, grid="mid", role="exploratory, report only"),
    "X-tailconf": dict(run="RUN-S-026", family="X", kind="z", raw="raw_tailconf", sign=1, grid="mid", role="exploratory, report only"),
    "X-len": dict(run="RUN-S-027", family="X", kind="z", raw="raw_len", sign=-1, grid="mid", role="exploratory, report only"),
    "X-wait": dict(run="RUN-S-028", family="X", kind="z", raw="raw_wait", sign=-1, grid="mid", role="exploratory, report only"),
    "X-ucslope": dict(run="RUN-S-029", family="X", kind="z", raw="raw_ucslope", sign=-1, grid="mid", role="exploratory, report only"),
}
HOLM_FAMILIES = {"C", "B", "X"}  # each has > 3 arms


# ----------------------------------------------------------------------------- data

def check_prereg() -> str:
    frozen = PREREG_DIR / "preregistration.frozen.md"
    expected = (PREREG_DIR / "preregistration.frozen.sha256").read_text(encoding="utf-8").split()[0].lower()
    actual = hashlib.sha256(frozen.read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"frozen pre-registration changed: {actual} != {expected}; refusing")
    return actual


def safe_id(model_id: str) -> str:
    return model_id.replace("/", "__")


def load_prefill() -> tuple[dict, dict]:
    """Per model: B scalars for the 36 train texts (keyed by problem_hash), ref stats, 50%-depth states."""
    per_model, states = {}, {}
    for mid in SMALL_MODELS:
        z = np.load(FEATURES / "prefill_v1" / f"{safe_id(mid)}.npz", allow_pickle=True)
        kind = z["kind"].astype(str)
        key = z["key"].astype(str)
        train, ref = kind == "train", kind == "ref"
        if ref.sum() != 100 or train.sum() != 36:
            raise SystemExit(f"{mid}: expected 100 ref + 36 train items, got {ref.sum()} / {train.sum()}")
        d50 = int(np.argmin(np.abs(z["depths"].astype(float) - 0.50)))
        out = {}
        for name in ("min20", "nocot_conf"):
            vals = z[name].astype(float)
            mu, sd = float(vals[ref].mean()), float(vals[ref].std(ddof=0))
            out[name] = dict(zip(key[train], (vals[train] - mu) / sd))
            out[f"{name}_ref"] = {"mean": mu, "std": sd}
        per_model[mid] = out
        states[mid] = {"keys": list(key[train]), "X": z["last_state"][train, d50, :].astype(np.float64),
                       "depth": float(z["depths"][d50]), "layer": int(z["layers"][d50])}
    return per_model, states


def build_table() -> tuple[pd.DataFrame, dict, dict]:
    df = pd.read_csv(FEATURES / "oracle_k8.csv")
    if len(df) != 37 or set(df["model_id"]) != set(SMALL_MODELS):
        raise SystemExit("oracle_k8.csv must hold the 37 small rows")
    prefill, states = load_prefill()
    keys = states[SMALL_MODELS[0]]["keys"]
    for mid in SMALL_MODELS:
        if set(states[mid]["keys"]) != set(keys):
            raise SystemExit("prefill train keys differ across models")
    missing = set(df["problem_hash"]) - set(keys)
    if missing:
        raise SystemExit(f"problem_hash not found in prefill keys: {sorted(missing)[:3]}")
    for name, col in (("min20", "f_b1"), ("nocot_conf", "f_b2")):
        zmat = pd.DataFrame({mid: pd.Series(prefill[mid][name]) for mid in SMALL_MODELS})
        centred = zmat.sub(zmat.mean(axis=1), axis=0)
        df[col] = [float(centred.loc[h, m]) for h, m in zip(df["problem_hash"], df["model_id"])]
    ref_stats = {mid: {k: v for k, v in prefill[mid].items() if k.endswith("_ref")} for mid in SMALL_MODELS}
    return df, states, ref_stats


# ------------------------------------------------------------------- threshold rule

def cb_pb(y: np.ndarray, pred: np.ndarray, w: np.ndarray) -> float:
    """0.5 * (pb-weighted TPR + pb-weighted TNR); always-true = 0.5."""
    parts = []
    for label in (1, 0):
        mask = y == label
        if mask.any():
            parts.append(float((w * mask * (pred == label)).sum() / (w * mask).sum()))
    return float(np.mean(parts)) if parts else float("nan")


def choose_tau(s: np.ndarray, y: np.ndarray, groups: np.ndarray, grid: str) -> float:
    w = cvb.pb_weights(y, groups)
    if grid == "agree":
        taus = AGREE_GRID
    else:
        u = np.unique(s)
        taus = (u[:-1] + u[1:]) / 2.0 if len(u) > 1 else u.copy()
    pred = s[None, :] >= taus[:, None]
    objs = []
    for label in (1, 0):
        mask = y == label
        if mask.any():
            objs.append(((pred == bool(label)) * (w * mask)[None, :]).sum(1) / (w * mask).sum())
    obj = np.mean(objs, axis=0)
    tied = taus[obj >= obj.max() - 1e-12]
    med = float(np.median(tied))
    if grid == "agree":
        return float(tied[np.argmin(np.abs(tied - med))])  # first tied grid point nearest the median
    return med


def tau_full(fold_taus: list[float]) -> float:
    vals, counts = np.unique(np.round(fold_taus, 12), return_counts=True)
    top = vals[counts == counts.max()]
    return float(np.median(top))


# ------------------------------------------------------------------- arm scoring

class Arm:
    """Produces the 37-row score vector for a fold (held-out family, training labels)."""

    def __init__(self, name: str, spec: dict, df: pd.DataFrame, states: dict):
        self.name, self.spec, self.df = name, spec, df
        self.sign = spec["sign"]
        self.model = df["model_id"].to_numpy()
        self.family = df["family_id"].to_numpy()
        self.text = df["problem_hash"].to_numpy()
        if spec["kind"] == "r12":
            self._prep_r12(states)

    # label-free per-model z over rows outside the held-out family
    def _z(self, raw: np.ndarray, held: str | None) -> np.ndarray:
        out = np.zeros(len(raw))
        for mid in SMALL_MODELS:
            m = self.model == mid
            ref = m & (self.family != held) if held is not None else m
            vals = raw[ref]
            vals = vals[np.isfinite(vals)]
            mu, sd = (vals.mean(), vals.std(ddof=0)) if len(vals) else (0.0, 0.0)
            out[m] = (raw[m] - mu) / sd if sd > 0 else 0.0
        return np.nan_to_num(out, nan=0.0)

    def _prep_r12(self, states: dict) -> None:
        self.r12 = {}
        for mid in SMALL_MODELS:
            X = states[mid]["X"]
            X = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1.0)
            idx = {k: i for i, k in enumerate(states[mid]["keys"])}
            self.r12[mid] = {"G": X @ X.T, "idx": idx}
        self.r12_keys = states[SMALL_MODELS[0]]["keys"]
        self.r12_layer = {mid: (states[mid]["layer"], states[mid]["depth"]) for mid in SMALL_MODELS}

    def _r12_scores(self, labels: dict[int, int]) -> np.ndarray:
        """labels: row index (0..36) -> label, training rows only."""
        z_by_model = {}
        for mid in SMALL_MODELS:
            info = self.r12[mid]
            pos = [info["idx"][self.text[r]] for r, l in labels.items() if self.model[r] == mid and l == 1]
            neg = [info["idx"][self.text[r]] for r, l in labels.items() if self.model[r] == mid and l == 0]
            if not pos or not neg:
                z_by_model[mid] = np.zeros(len(self.r12_keys))
                continue
            proj = info["G"][:, pos].mean(1) - info["G"][:, neg].mean(1)
            sd = proj.std()
            z_by_model[mid] = (proj - proj.mean()) / sd if sd > 0 else np.zeros_like(proj)
        mean_z = np.mean([z_by_model[m] for m in SMALL_MODELS], axis=0)
        out = np.zeros(len(self.df))
        for r in range(len(self.df)):
            i = self.r12[self.model[r]]["idx"][self.text[r]]
            out[r] = z_by_model[self.model[r]][i] - mean_z[i]
        return out

    def scores(self, held: str | None, labels: dict[int, int] | None) -> np.ndarray:
        kind = self.spec["kind"]
        if kind == "fixed":
            s = self.df[self.spec["col"]].to_numpy(dtype=float)
        elif kind == "z":
            s = self._z(self.df[self.spec["raw"]].to_numpy(dtype=float), held)
        elif kind == "tie":
            s = self.df[self.spec["col"]].to_numpy(dtype=float) + 0.01 * self._z(
                self.df[self.spec["raw"]].to_numpy(dtype=float), held)
        else:
            s = self._r12_scores(labels or {})
        return self.sign * s

    @property
    def label_dependent(self) -> bool:
        return self.spec["kind"] == "r12"


def problem_mean(s: np.ndarray, text: np.ndarray) -> np.ndarray:
    ser = pd.Series(s)
    return ser.groupby(text).transform("mean").to_numpy()


def run_lopo(arm: Arm, lab: np.ndarray, y: np.ndarray, groups: np.ndarray, splits: list,
             fold_scores: list | None = None, transform=None) -> dict:
    """LOPO with the §2 threshold rule. lab: indices (into 37) of labeled rows; y, groups aligned to lab."""
    pred = np.zeros(len(y), dtype=int)
    oof = np.zeros(len(y))
    taus = []
    for f, (tr, te) in enumerate(splits):
        if fold_scores is not None and not arm.label_dependent:
            s = fold_scores[f]
        else:
            held = groups[te][0]
            s = arm.scores(held, {int(lab[i]): int(y[i]) for i in tr})
        if transform is not None:
            s = transform(s)
        s_lab = s[lab]
        tau = choose_tau(s_lab[tr], y[tr], groups[tr], arm.spec["grid"])
        taus.append(tau)
        pred[te] = (s_lab[te] >= tau).astype(int)
        oof[te] = s_lab[te]
    return {"pred": pred, "oof": oof, "taus": taus}


def pb(y, pred, groups) -> float:
    return float((cvb.pb_weights(y, groups) * (pred == y)).sum())


def auroc(y, s) -> float | None:
    return float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else None


def auroc_ci(y, s, groups, n_boot: int, seed: int) -> list | None:
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in uniq}
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([idx_by[g] for g in rng.choice(uniq, size=len(uniq), replace=True)])
        if len(np.unique(y[idx])) > 1:
            vals.append(roc_auc_score(y[idx], s[idx]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else None


def control_problem_text_len(texts, y, splits) -> np.ndarray:
    pred = np.zeros(len(y), dtype=int)
    loglen = np.log1p(np.array([len(t) for t in texts], dtype=float))[:, None]
    for tr, te in splits:
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=5000)
        Xtr = sparse.hstack([vec.fit_transform(texts[tr]), sparse.csr_matrix(loglen[tr])]).tocsr()
        Xte = sparse.hstack([vec.transform(texts[te]), sparse.csr_matrix(loglen[te])]).tocsr()
        est = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)
        pred[te] = (cvb.fit_proba(est, Xtr, y[tr], Xte) >= 0.5).astype(int)
    return pred


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, running, out = len(items), 0.0, {}
    for i, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[name] = running
    return out


# ---------------------------------------------------------------------------- main

def evaluate(name: str, arm: Arm, df: pd.DataFrame, args, base: dict) -> dict:
    lab, y, groups, splits = base["lab"], base["y"], base["groups"], base["splits"]
    t0 = time.time()
    fold_scores = None
    if not arm.label_dependent:
        fold_scores = [arm.scores(groups[te][0], None) for _, te in splits]
    main = run_lopo(arm, lab, y, groups, splits, fold_scores)
    pred, oof = main["pred"], main["oof"]
    m = cvb.metrics(y, pred, groups)
    w_all = cvb.pb_weights(y, groups)
    m["class_balanced_pb_acc"] = cb_pb(y, pred, w_all)
    m["auroc"] = auroc(y, oof)

    # row-level label permutation, whole pipeline re-run
    rng = np.random.default_rng(args.seed + 1)
    hits = 0
    for _ in range(args.permutations):
        yp = rng.permutation(y)
        r = run_lopo(arm, lab, yp, groups, splits, fold_scores)
        hits += pb(yp, r["pred"], groups) >= m[RANK] - 1e-12
    perm_p = (hits + 1) / (args.permutations + 1)

    # random label per problem (Hewitt-Liang), same pipeline
    rng = np.random.default_rng(args.seed + 2)
    uniq, inv = np.unique(groups, return_inverse=True)
    rate = float(y.mean())
    rl = []
    for _ in range(args.rlpp_draws):
        yr = (rng.random(len(uniq)) < rate).astype(int)[inv]
        r = run_lopo(arm, lab, yr, groups, splits, fold_scores)
        rl.append(pb(yr, r["pred"], groups))
    rlpp = {"draws": args.rlpp_draws, "label_rate": rate, f"{RANK}_mean": float(np.mean(rl)),
            f"{RANK}_sd": float(np.std(rl)), "selectivity": float(m[RANK] - np.mean(rl))}

    # problem-mean control (report only)
    text = arm.text
    pm = run_lopo(arm, lab, y, groups, splits, fold_scores, transform=lambda s: problem_mean(s, text))
    pm_block = {RANK: pb(y, pm["pred"], groups), "accuracy": float((pm["pred"] == y).mean()),
                "note": "report only: score replaced by its per-text mean over the small rows"}

    controls = dict(base["controls"])
    controls["random_label_per_problem"] = {RANK: rlpp[f"{RANK}_mean"], "draws": args.rlpp_draws}
    best_name, best_val = max(((k, v[RANK]) for k, v in controls.items()), key=lambda kv: kv[1])

    # WPA (not estimable on small train, but computed honestly), by family and by exact text
    model_ids = df["model_id"].to_numpy()[lab]
    efforts = df["reasoning_effort"].astype(str).to_numpy()[lab]
    wpa, blocks = cvb.within_problem_pairs(oof, y, groups, model_ids, efforts)
    wpa["permutation_p"] = cvb.within_problem_permutation_p(blocks, wpa["concordant"], args.wp_permutations, args.seed + 3)
    wpa_text, _ = cvb.within_problem_pairs(oof, y, df["problem_hash"].to_numpy()[lab], model_ids, efforts)
    wpa["n_pairs_exact_text"] = wpa_text["n_pairs"]
    wpa["grouping"] = "family_id"
    wpa["status"] = "not estimable (0 pairs)" if wpa["wpa"] is None else "estimated"

    # per model
    per_model, within_ok, within_detail = {}, True, {}
    cp = base["config_prior_pred"]
    for mid in SMALL_MODELS:
        mk = model_ids == mid
        yk, pk = y[mk], pred[mk]
        bal = float(0.5 * ((pk[yk == 1] == 1).mean() + (pk[yk == 0] == 0).mean())) if len(np.unique(yk)) > 1 else None
        per_model[mid] = {"n": int(mk.sum()), "robust_rate": float(yk.mean()), "accuracy": float((pk == yk).mean()),
                          "balanced_accuracy": bal, "config_prior_accuracy": float((cp[mk] == yk).mean()),
                          "predicted_robust_rate": float(pk.mean())}
        if mid in WITHIN_MODEL_CHECK:
            ok = bal is not None and bal > 0.5
            within_detail[mid] = {"balanced_accuracy": bal, "passes": ok}
            within_ok = within_ok and ok

    # full-data score for the report-only Spearman over all 37 rows (R12: direction fit on all 34, in-sample)
    full = arm.scores(None, {int(lab[i]): int(y[i]) for i in range(len(y))})
    md = df["max_drop"].to_numpy(dtype=float)
    rho = spearmanr(full, md)
    null_mask = df["is_robust"].isna().to_numpy()

    # τ_full and, for C8, the bundle τ for the K = 6 / 4 columns (same rule; metrics not decision inputs)
    extra_tau = {}
    if name == "C8":
        for col in ("f_agree8k_k6", "f_agree8k_k4"):
            sub = Arm(name, dict(arm.spec, col=col), df, {})
            r = run_lopo(sub, lab, y, groups, splits, [sub.scores(groups[te][0], None) for _, te in splits])
            extra_tau[col] = {"tau_full": tau_full(r["taus"]), "fold_taus": r["taus"]}

    res = {
        "schema_version": 1,
        "exp_id": arm.spec["run"],
        "created": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "agent": base["agent"],
        "description": f"prereg arm {name} ({arm.spec['role']}); sign {arm.sign:+d}; fixed-sign global threshold, LOPO by family",
        "tags": ["small-track", "prereg", f"family-{arm.spec['family']}", "between-problem-only"],
        "features_file": "SIDDHANT_WORK/features/oracle_k8.csv" + (" + prefill_v1/*.npz" if arm.spec["kind"] in ("r12",) or name.startswith("B") else ""),
        "features_sha256": base["features_sha256"],
        "feature_columns": [arm.spec.get("col") or arm.spec.get("raw") or "r12_diffmean_d50"],
        "n_rows": int(len(y)),
        "n_problems": int(len(np.unique(groups))),
        "n_dropped_unlabeled": int(null_mask.sum()),
        "label_positive_rate": float(y.mean()),
        "cv": {"scheme": "leave-one-family-out", "n_splits": len(splits), "seed": args.seed, "grouping": "family_id"},
        "model": {"kind": "prereg fixed-sign threshold", "arm": name, "sign": arm.sign, "grid": arm.spec["grid"],
                  "threshold_rule": "in-fold max problem-weighted class-balanced accuracy; ties -> median",
                  "tau_full": tau_full(main["taus"]), "fold_taus": main["taus"], "bundle_tau_other_K": extra_tau or None,
                  "spec": {k: v for k, v in arm.spec.items() if k != "run"},
                  "r12_layers": getattr(arm, "r12_layer", None)},
        "metrics": m,
        "ci": {**cvb.cluster_bootstrap(y, pred, groups, args.bootstrap, args.seed),
               "auroc": auroc_ci(y, oof, groups, args.auroc_bootstrap, args.seed)},
        "controls": controls,
        "best_control": {"name": best_name, RANK: best_val},
        "permutation_p": perm_p,
        "permutation_p_holm": None,
        "n_permutations": args.permutations,
        "wpa": wpa,
        "wpa_underpowered": True,
        "random_label_per_problem": rlpp,
        "problem_mean_control": pm_block,
        "per_config": per_model,
        "within_model_check": {"passes": within_ok, "models": within_detail, "rule": "balanced accuracy > 0.50 for models with >= 9 labeled rows"},
        "spearman_max_drop": {"rho": float(rho.statistic), "p": float(rho.pvalue), "n": 37,
                              "expected": "negative (higher score -> robust -> smaller drop)",
                              "null_rows": {"score": [float(v) for v in full[null_mask]], "max_drop": [float(v) for v in md[null_mask]]},
                              "note": "report only" + ("; R12 direction fit on all 34 labels (in-sample)" if arm.label_dependent else "")},
        "conditional_logit": {"status": "not identified: 0 mixed strata (every family concordant)"},
        "evidence_label": "between-problem evidence only; within-problem discrimination untested",
        "prereg": {"frozen_sha256": base["prereg_sha"], "arm": name, "family": arm.spec["family"], "role": arm.spec["role"]},
        "runtime_seconds": None,
    }
    res["_oof"] = pd.DataFrame({"row": lab, "family_id": groups, "model_id": model_ids, "is_robust": y,
                                "score": oof, "pred": pred})
    res["runtime_seconds"] = round(time.time() - t0, 2)
    return res


def apply_gate(res: dict) -> None:
    m, p_adj = res["metrics"], res["permutation_p_holm"] if res["permutation_p_holm"] is not None else res["permutation_p"]
    best = res["best_control"][RANK]
    reasons = []
    if m[RANK] < 0.60:
        reasons.append(f"pb-acc {m[RANK]:.3f} < 0.60")
    if m[RANK] < best + 0.05 - 1e-12:
        reasons.append(f"pb-acc {m[RANK]:.3f} < best control ({res['best_control']['name']} {best:.3f}) + 0.05")
    if p_adj >= 0.10:
        reasons.append(f"row permutation p {p_adj:.4f} >= 0.10" + (" (Holm)" if res["permutation_p_holm"] is not None else ""))
    if m["auroc"] is None or m["auroc"] <= 0.5:
        reasons.append(f"AUROC {m['auroc']:.3f} <= 0.5 in the registered direction (wrong sign = FAIL, never a flip)")
    if not res["within_model_check"]["passes"]:
        bad = [k.split('/')[-1] for k, v in res["within_model_check"]["models"].items() if not v["passes"]]
        reasons.append("within-model balanced accuracy <= 0.50 for " + ", ".join(bad))
    soft = None
    if res["prereg"]["family"] == "C":
        soft_reasons = []
        if m["auroc"] is None or m["auroc"] <= 0.5:
            soft_reasons.append("sign")
        if m[RANK] < 0.55:
            soft_reasons.append(f"pb-acc {m[RANK]:.3f} < 0.55")
        if m["class_balanced_pb_acc"] < 0.55:
            soft_reasons.append(f"class-balanced pb-acc {m['class_balanced_pb_acc']:.3f} < 0.55")
        if res["random_label_per_problem"]["selectivity"] <= 0:
            soft_reasons.append(f"selectivity {res['random_label_per_problem']['selectivity']:+.3f} <= 0")
        soft = {"passed": not soft_reasons, "reasons": soft_reasons}
    res["gate"] = {
        "rule": "prereg §3.2 Amendment A1 (0 small pairs)",
        "passed": not reasons, "reasons": reasons,
        "criterion_1_wpa": "not estimable (0 pairs): neither passes nor blocks",
        "wpa_passed": None, "soft": soft,
        "min": 0.60, "margin": 0.05, "max_p": 0.10,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--permutations", type=int, default=2000)
    ap.add_argument("--rlpp-draws", type=int, default=200)
    ap.add_argument("--wp-permutations", type=int, default=10000)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--auroc-bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    cvb.c.setup_io()

    prereg_sha = check_prereg()
    names = [a.strip() for a in args.arms.split(",") if a.strip()]
    unknown = set(names) - set(ARMS)
    if unknown:
        raise SystemExit(f"unknown arms {unknown}; registered: {list(ARMS)}")
    if set(names) != set(ARMS):
        print("WARNING: subset of arms; Holm families are computed over the arms run here only")

    df, states, ref_stats = build_table()
    lab = np.flatnonzero(df["is_robust"].notna().to_numpy())
    y = df["is_robust"].iloc[lab].map(cvb.parse_label).astype(int).to_numpy()
    groups = df["family_id"].astype(str).to_numpy()[lab]
    splits = cvb.make_splits(groups, 0, args.seed)
    texts = df["problem"].astype(str).to_numpy()[lab]
    config = (df["model_id"].astype(str) + "|" + df["reasoning_effort"].astype(str)).to_numpy()[lab]
    cp_pred = cvb.control_config_prior(config, y, splits)
    controls = {
        "always_true": cvb.metrics(y, np.ones_like(y), groups),
        "always_false": cvb.metrics(y, np.zeros_like(y), groups),
        "config_prior": cvb.metrics(y, cp_pred, groups),
        "problem_text": cvb.metrics(y, control_problem_text_len(texts, y, splits), groups),
    }
    me = cvb.c.identity(cvb.c.load_team())
    feat_sha = hashlib.sha256((FEATURES / "oracle_k8.csv").read_bytes()).hexdigest()
    base = {"lab": lab, "y": y, "groups": groups, "splits": splits, "controls": controls,
            "config_prior_pred": cp_pred, "agent": me["agent_label"] if me else "Siddhant's agent",
            "features_sha256": feat_sha, "prereg_sha": prereg_sha}
    print(f"{len(y)} labeled rows / {len(np.unique(groups))} families; prereg sha {prereg_sha[:12]} OK")
    print("controls: " + ", ".join(f"{k} {v[RANK]:.3f}" for k, v in controls.items()))

    results = {}
    for name in names:
        arm = Arm(name, ARMS[name], df, states)
        results[name] = evaluate(name, arm, df, args, base)
        r = results[name]
        print(f"  {name:<11}{r['exp_id']}  pb-acc {r['metrics'][RANK]:.3f}  cb {r['metrics']['class_balanced_pb_acc']:.3f}  "
              f"AUROC {r['metrics']['auroc']:.3f}  perm p {r['permutation_p']:.4f}  sel {r['random_label_per_problem']['selectivity']:+.3f}  "
              f"tau {r['model']['tau_full']:.4g}  ({r['runtime_seconds']} s)")

    holm_out = {}
    for fam in HOLM_FAMILIES:
        members = {n: results[n]["permutation_p"] for n in names if ARMS[n]["family"] == fam}
        if len(members) > 3:
            adj = holm(members)
            holm_out[fam] = {"raw": members, "holm": adj}
            for n, p in adj.items():
                results[n]["permutation_p_holm"] = p
    for n in names:
        apply_gate(results[n])

    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    summary = {"created": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), "prereg_sha256": prereg_sha,
               "n_rows": int(len(y)), "n_families": int(len(np.unique(groups))), "controls": controls,
               "ref_stats_b": ref_stats, "arms": {}}
    for n in names:
        r = results[n]
        out_dir = EXPERIMENTS / r["exp_id"]
        if (out_dir / "results.json").exists() and not args.overwrite:
            raise SystemExit(f"{out_dir / 'results.json'} exists; pass --overwrite")
        out_dir.mkdir(parents=True, exist_ok=True)
        r.pop("_oof").to_csv(out_dir / "oof_predictions.csv", index=False)
        (out_dir / "results.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
        summary["arms"][n] = {
            "run": r["exp_id"], "family": ARMS[n]["family"], "role": ARMS[n]["role"], "sign": r["model"]["sign"],
            "pb_acc": r["metrics"][RANK], "pb_acc_ci": r["ci"].get(RANK), "class_balanced_pb_acc": r["metrics"]["class_balanced_pb_acc"],
            "accuracy": r["metrics"]["accuracy"], "auroc": r["metrics"]["auroc"], "auroc_ci": r["ci"]["auroc"],
            "perm_p": r["permutation_p"], "perm_p_holm": r["permutation_p_holm"],
            "rlpp_mean": r["random_label_per_problem"][f"{RANK}_mean"], "selectivity": r["random_label_per_problem"]["selectivity"],
            "best_control": r["best_control"], "problem_mean_control": r["problem_mean_control"][RANK],
            "within_model": {k.split('/')[-1]: v["balanced_accuracy"] for k, v in r["within_model_check"]["models"].items()},
            "spearman_max_drop": r["spearman_max_drop"]["rho"], "tau_full": r["model"]["tau_full"],
            "bundle_tau_other_K": r["model"]["bundle_tau_other_K"],
            "wpa": r["wpa"]["status"], "gate_passed": r["gate"]["passed"], "gate_reasons": r["gate"]["reasons"],
            "soft": r["gate"]["soft"],
        }
    (SUMMARY_DIR / "holm.json").write_text(json.dumps(holm_out, indent=2), encoding="utf-8")
    (SUMMARY_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nGate (A1):")
    for n in names:
        g = results[n]["gate"]
        ph = results[n]["permutation_p_holm"]
        print(f"  {n:<11}{'PASS' if g['passed'] else 'FAIL'}  p_holm {ph if ph is None else round(ph, 4)}  "
              f"soft {None if g['soft'] is None else g['soft']['passed']}  {'; '.join(g['reasons'])}")
    print(f"wrote {SUMMARY_DIR.relative_to(ROOT)}/summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
