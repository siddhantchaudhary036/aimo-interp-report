#!/usr/bin/env python3
"""Lab evaluation of the 5 Submission-2 arms exactly as pre-registered (prereg-sub2 §5, §6, §7; plan item 9).

**Agent: Siddhant's agent** (workflow wf_bcbbc4157bedbf64, step analysis-loop). CPU, $0.

Nothing is fitted on the lab. Every arm score is recomputed from the raw lab features in
`SIDDHANT_WORK/features/lab_v1.csv` with the frozen §3.4 normalizers in
`experiments/PREREG-SUB2/constants.json`, and the prediction is `S >= tau` at the frozen train tau.
Unit = (model_id, lab_id); group = lab_id (each lab problem is its own family: distinct MATH-500
items, near-duplicates filtered, §2.1). Before anything is computed the script checks that
(i) the frozen snapshot still hashes to its .sha256, (ii) the live prereg starts with the snapshot's
bytes, (iii) every file pinned in amendment A1 still has its pinned sha256 (constants.json included).

Shippable family (Holm over 5, registration order; RUN IDs): X-ansminp RUN-S-041, X-wait RUN-S-042,
RA RUN-S-043, AGT RUN-S-044, B1- RUN-S-045 (RUN-S-040 stays reserved for the skipped wave 2, A1).
Report-only family (§3.6, separate Holm): ORACLE-acc, C4; PM-<arm> problem-mean controls.

Run from the repo root:
  .venv\\Scripts\\python.exe SIDDHANT_WORK/tools/lab_eval.py [--overwrite]
Writes SIDDHANT_WORK/experiments/<RUN>/{results.json,oof_predictions.csv} per shippable arm and
SIDDHANT_WORK/experiments/LAB-V1-EVAL/summary.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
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

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "tools"))
sys.path.insert(0, str(WORK / "v2"))
import features_v2 as fv  # noqa: E402
import prereg_eval as pe  # noqa: E402

cvb = pe.cvb
RANK = pe.RANK
PREREG = WORK / "preregistration-sub2.md"
PDIR = WORK / "experiments" / "PREREG-SUB2"
CONSTANTS = PDIR / "constants.json"
LAB_CSV = WORK / "features" / "lab_v1.csv"
LABEL_SUMMARY = WORK / "data" / "lab-v1" / "label_summary.json"
TRAIN_ROWS = WORK / "data" / "train-main-v2" / "rows_small.jsonl"
OUT_DIR = WORK / "experiments" / "LAB-V1-EVAL"
SMALL = ("Qwen/Qwen3.5-4B", "Skywork/Skywork-OR1-Math-7B", "allenai/Olmo-3-7B-Think",
         "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B")
REG_ORDER = list(fv.ARMS)
RUN_IDS = {"X-ansminp": "RUN-S-041", "X-wait": "RUN-S-042", "RA": "RUN-S-043", "AGT": "RUN-S-044", "B1-": "RUN-S-045"}
AGENT = "Siddhant's agent"
# frozen seeds / draws (§5, §6)
N_ROW_PERM, SEED_ROW_PERM = 2000, 1
N_WP_PERM, SEED_WP_PERM = 10000, 3
N_AUROC_BOOT, SEED_AUROC = 1000, 0
N_RLPP, SEED_RLPP = 200, 2
N_PB_BOOT, SEED_PB_BOOT = 1000, 0
MIN_PAIRS = 8
WITHIN_MODEL_MIN_ROWS, WITHIN_MODEL_MIN_CLASS = 9, 2


# ----------------------------------------------------------------------------- integrity

def _lf(b: bytes) -> bytes:
    return b.replace(b"\r\n", b"\n")


def check_prereg() -> str:
    frozen = PDIR / "preregistration-sub2.frozen.md"
    expected = (PDIR / "preregistration-sub2.frozen.sha256").read_text(encoding="utf-8").split()[0].lower()
    data = frozen.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise SystemExit(f"frozen prereg-sub2 changed: {actual} != {expected}; refusing")
    if not _lf(PREREG.read_bytes()).startswith(_lf(data)):
        raise SystemExit("live preregistration-sub2.md does not start with the frozen snapshot; refusing")
    return actual


def a1_pins() -> dict[str, str]:
    """{path under SIDDHANT_WORK: sha256} from the amendment A1 table of the live prereg."""
    text = PREREG.read_text(encoding="utf-8")
    start = text.index("### Amendment A1")
    pins = {}
    for m in re.finditer(r"^\| `([^`]+)`[^|]*\| `([0-9a-f]{64})` \|", text[start:], re.M):
        pins[m.group(1)] = m.group(2)
    if "experiments/PREREG-SUB2/constants.json" not in pins:
        raise SystemExit("amendment A1 does not pin constants.json; refusing")
    return pins


def check_pins() -> dict:
    out = {}
    for rel, sha in a1_pins().items():
        actual = hashlib.sha256(_lf((WORK / rel).read_bytes())).hexdigest()
        if actual != sha:
            raise SystemExit(f"A1 pin mismatch for {rel}: {actual} != {sha}; refusing")
        out[rel] = sha
    return out


# ----------------------------------------------------------------------------- data

def load_lab(consts: dict) -> pd.DataFrame:
    """lab_v1.csv with every arm score recomputed from raw features and the frozen normalizers."""
    df = pd.read_csv(LAB_CSV)
    norms = consts["normalizers"]["trace"]
    for arm in REG_ORDER + ["C4"]:
        vals = []
        for r in df.itertuples(index=False):
            feats = {"agree": r.agree, "wait": r.wait, "ansminp": r.ansminp, "tailconf": r.tailconf}
            if arm == "C4":
                vals.append(float(r.agree))
                continue
            z = fv.z_feats(feats, norms[r.model_id])
            vals.append(fv.arm_score(arm, feats, z, r.b1_centred))
        s = np.asarray(vals, dtype=float)
        stored = df[f"score_{arm}"].to_numpy(dtype=float)
        same = (np.isnan(s) & np.isnan(stored)) | np.isclose(s, stored, rtol=0, atol=1e-9)
        if not same.all():
            raise SystemExit(f"{arm}: recomputed scores differ from lab_v1.csv score_{arm}")
        df[f"S_{arm}"] = s
    df["S_ORACLE-acc"] = df["acc_orig"].astype(float)
    return df


def train_table() -> pd.DataFrame:
    rows = [json.loads(l) for l in TRAIN_ROWS.read_text(encoding="utf-8").splitlines() if l.strip()]
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- controls

def config_prior_pred(train: pd.DataFrame, model_ids: np.ndarray) -> tuple[np.ndarray, dict]:
    lab = train[train["is_robust"].notna()]
    rates = {m: float(lab.loc[lab["model_id"] == m, "is_robust"].astype(bool).mean()) for m in SMALL}
    return np.array([int(rates[m] >= 0.5) for m in model_ids]), rates


def problem_text_pred(train: pd.DataFrame, texts: np.ndarray) -> np.ndarray:
    """§6: TF-IDF (1-2 grams, sublinear, 5,000) + log(1 + chars), L2 logreg C=1 balanced, fitted once
    on the 34 labelled small train rows, applied to the lab originals, P >= 0.5."""
    lab = train[train["is_robust"].notna()]
    tr_text = lab["problem"].astype(str).to_numpy()
    y = lab["is_robust"].astype(bool).astype(int).to_numpy()
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=5000)
    ll = lambda t: sparse.csr_matrix(np.log1p(np.array([len(x) for x in t], dtype=float))[:, None])  # noqa: E731
    Xtr = sparse.hstack([vec.fit_transform(tr_text), ll(tr_text)]).tocsr()
    Xte = sparse.hstack([vec.transform(texts), ll(texts)]).tocsr()
    est = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)
    return (cvb.fit_proba(est, Xtr, y, Xte) >= 0.5).astype(int)


# ----------------------------------------------------------------------------- metrics

def _none_if_nan(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


def wpa_block(s, y, groups, model_ids, n_perm=N_WP_PERM, seed=SEED_WP_PERM) -> dict:
    efforts = np.array(["default"] * len(y))
    wpa, blocks = cvb.within_problem_pairs(s, y, groups, model_ids, efforts)
    wpa["permutation_p"] = cvb.within_problem_permutation_p(blocks, wpa["concordant"], n_perm, seed)
    wpa["permutation_p_for_holm"] = 1.0 if wpa["permutation_p"] is None else wpa["permutation_p"]
    wpa["grouping"] = "lab_id"
    wpa["status"] = ("not estimable (0 pairs)" if wpa["wpa"] is None
                     else ("estimated" if wpa["n_pairs"] >= MIN_PAIRS else f"descriptive only (n_pairs < {MIN_PAIRS})"))
    wpa["underpowered"] = wpa["n_pairs"] < MIN_PAIRS
    return wpa


def row_perm_p(y, pred, groups, observed, n_perm=N_ROW_PERM, seed=SEED_ROW_PERM) -> float:
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_perm):
        yp = rng.permutation(y)
        hits += pe.pb(yp, pred, groups) >= observed - 1e-12
    return (hits + 1) / (n_perm + 1)


def rlpp(y, pred, groups, observed, draws=N_RLPP, seed=SEED_RLPP) -> dict:
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    rate = float(y.mean())
    vals = []
    for _ in range(draws):
        yr = (rng.random(len(uniq)) < rate).astype(int)[inv]
        vals.append(pe.pb(yr, pred, groups))
    return {"draws": draws, "label_rate": rate, f"{RANK}_mean": float(np.mean(vals)), f"{RANK}_sd": float(np.std(vals)),
            "selectivity": float(observed - np.mean(vals))}


def per_model(y, pred, model_ids) -> dict:
    out = {}
    for m in SMALL:
        k = model_ids == m
        yk, pk = y[k], pred[k]
        n = int(k.sum())
        bal = (float(0.5 * ((pk[yk == 1] == 1).mean() + (pk[yk == 0] == 0).mean()))
               if n and len(np.unique(yk)) > 1 else None)
        out[m] = {"n": n, "n_robust": int(yk.sum()), "n_nonrobust": int(n - yk.sum()),
                  "robust_share": float(yk.mean()) if n else None, "accuracy": float((pk == yk).mean()) if n else None,
                  "balanced_accuracy": bal, "predicted_true_share": float(pk.mean()) if n else None}
    return out


def within_model_check(pm: dict) -> dict:
    models = {}
    for m, v in pm.items():
        if v["n"] >= WITHIN_MODEL_MIN_ROWS and v["n_robust"] >= WITHIN_MODEL_MIN_CLASS and v["n_nonrobust"] >= WITHIN_MODEL_MIN_CLASS:
            models[m] = {"balanced_accuracy": v["balanced_accuracy"],
                         "passes": v["balanced_accuracy"] is not None and v["balanced_accuracy"] > 0.5}
    return {"checked_models": models, "passes": all(v["passes"] for v in models.values()),
            "rule": "lab balanced accuracy > 0.50 for every model with >= 9 labelled lab rows incl. >= 2 of each class; others report-only",
            "n_checked": len(models)}


def spearman(s, max_drop) -> dict:
    ok = np.isfinite(s) & np.isfinite(max_drop)
    n = int(ok.sum())
    if n < 3 or np.unique(s[ok]).size < 2 or np.unique(max_drop[ok]).size < 2:
        return {"rho": None, "p": None, "n": n, "note": "not computable (constant input or n < 3)", "expected": "negative"}
    r = spearmanr(s[ok], max_drop[ok])
    return {"rho": _none_if_nan(float(r.statistic)), "p": _none_if_nan(float(r.pvalue)), "n": n, "expected": "negative"}


def problem_mean_scores(df_all: pd.DataFrame, col: str) -> pd.Series:
    """Per lab_id mean of the score over all rows (all models, any label) with a finite score."""
    s = df_all[col].astype(float)
    return s.where(np.isfinite(s)).groupby(df_all["lab_id"]).transform("mean")


def score_arm(s, tau, y, groups, model_ids, n_perm=N_ROW_PERM, n_wp=N_WP_PERM) -> dict:
    """All §5 metrics for one score vector on the labelled rows (tau None -> threshold-free metrics only)."""
    out = {"wpa": wpa_block(s, y, groups, model_ids, n_perm=n_wp),
           "auroc": pe.auroc(y, s), "auroc_ci": pe.auroc_ci(y, s, groups, N_AUROC_BOOT, SEED_AUROC)}
    if tau is None:
        return out
    pred = (s >= tau).astype(int)
    m = cvb.metrics(y, pred, groups)
    m["class_balanced_pb_acc"] = pe.cb_pb(y, pred, cvb.pb_weights(y, groups))
    m["auroc"] = out["auroc"]
    out.update({"pred": pred, "metrics": m,
                "ci": {**cvb.cluster_bootstrap(y, pred, groups, N_PB_BOOT, SEED_PB_BOOT), "auroc": out["auroc_ci"]},
                "permutation_p": row_perm_p(y, pred, groups, m[RANK], n_perm),
                "rlpp": rlpp(y, pred, groups, m[RANK]),
                "per_model": per_model(y, pred, model_ids)})
    out["within_model"] = within_model_check(out["per_model"])
    return out


def go_gate(r: dict, best_control: float) -> dict:
    """§7 go criteria (all required)."""
    w = r["wpa"]
    reasons = []
    if w["n_pairs"] < MIN_PAIRS:
        reasons.append(f"1: n_pairs {w['n_pairs']} < {MIN_PAIRS} (underpowered)")
    if w["wpa"] is None or w["wpa"] < 0.65:
        reasons.append(f"2: WPA {w['wpa']} < 0.65 or not estimable")
    if r["wp_p_holm"] >= 0.10:
        reasons.append(f"3: Holm within-problem p {r['wp_p_holm']:.4f} >= 0.10")
    if w["wpa"] is None or w["wpa"] <= 0.5 or r["auroc"] is None or r["auroc"] <= 0.5:
        reasons.append(f"4: sign not shown (WPA {w['wpa']}, AUROC {r['auroc']}; needs both > 0.50)")
    pb = r["metrics"][RANK] if r.get("metrics") else None
    if pb is None or pb < 0.60 or pb < best_control + 0.05 - 1e-12 or r["perm_p_holm"] >= 0.10:
        reasons.append(f"5: pb-acc {pb} vs 0.60 / best control {best_control:.3f} + 0.05 / Holm row-perm p {r['perm_p_holm']:.4f}")
    if r.get("within_model") and not r["within_model"]["passes"]:
        reasons.append("6: within-model balanced accuracy <= 0.50 for " + ", ".join(
            k.split("/")[-1] for k, v in r["within_model"]["checked_models"].items() if not v["passes"]))
    return {"passed": not reasons, "reasons": reasons, "rule": "prereg-sub2 §7 (all required)"}


# ----------------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    cvb.c.setup_io()
    t0 = time.time()
    prereg_sha = check_prereg()
    pins = check_pins()
    consts = json.loads(CONSTANTS.read_text(encoding="utf-8"))
    if consts["prereg_frozen_sha256"] != prereg_sha:
        raise SystemExit("constants.json was built against another prereg snapshot; refusing")
    taus = consts["tau"]
    df_all = load_lab(consts)
    label_summary = json.loads(LABEL_SUMMARY.read_text(encoding="utf-8"))

    lab_mask = df_all["label"].isin(["robust", "non-robust"]).to_numpy()
    d = df_all[lab_mask].reset_index(drop=True)
    y = (d["label"] == "robust").astype(int).to_numpy()
    groups = d["lab_id"].astype(str).to_numpy()
    model_ids = d["model_id"].astype(str).to_numpy()
    solved = df_all[df_all["label"] != "unsolved"]
    md_solved = solved["max_drop"].to_numpy(dtype=float)
    n_rob, n_non = int(y.sum()), int(len(y) - y.sum())
    informative = n_rob >= 3 and n_non >= 3
    print(f"prereg {prereg_sha[:12]} OK; {len(pins)} A1 pins OK (constants.json {pins['experiments/PREREG-SUB2/constants.json'][:12]})")
    print(f"lab: {len(df_all)} rows, {len(d)} labelled ({n_rob} robust / {n_non} non-robust) over "
          f"{len(np.unique(groups))} problems; informative={informative}")

    # controls (§6)
    train = train_table()
    cp_pred, cp_rates = config_prior_pred(train, model_ids)
    pt_pred = problem_text_pred(train, d["problem"].astype(str).to_numpy())
    control_preds = {"always_true": np.ones_like(y), "always_false": np.zeros_like(y),
                     "config_prior": cp_pred, "problem_text": pt_pred}
    controls = {k: {**cvb.metrics(y, p, groups), "class_balanced_pb_acc": pe.cb_pb(y, p, cvb.pb_weights(y, groups))}
                for k, p in control_preds.items()}
    controls["config_prior"].update({"train_robust_rates": cp_rates, "equals_always_true": bool((cp_pred == 1).all())})
    controls["problem_text"]["fit"] = "once on 34 labelled small train rows"

    # shippable arms (§5 items 1-5)
    res = {}
    for arm in REG_ORDER:
        s = d[f"S_{arm}"].to_numpy(dtype=float)
        evaluated = bool(np.isfinite(s).all()) and len(s) > 0
        r = {"arm": arm, "run": RUN_IDS[arm], "sign": fv.SIGNS[arm], "tau": taus[arm], "evaluated": evaluated}
        if evaluated:
            r.update(score_arm(s, taus[arm], y, groups, model_ids))
            r["spearman_max_drop"] = spearman(solved[f"S_{arm}"].to_numpy(dtype=float), md_solved)
            pm = problem_mean_scores(df_all, f"S_{arm}")[lab_mask].to_numpy()
            pm_pred = (pm >= taus[arm]).astype(int)
            r["problem_mean_control"] = {RANK: pe.pb(y, pm_pred, groups), "accuracy": float((pm_pred == y).mean()),
                                         "wpa": cvb.within_problem_pairs(pm, y, groups, model_ids, np.array(["default"] * len(y)))[0]["wpa"]}
            r["best_control"] = max(((k, v[RANK]) for k, v in {**controls, "random_label_per_problem": {RANK: r["rlpp"][f"{RANK}_mean"]}}.items()),
                                    key=lambda kv: kv[1])
        else:
            r.update({"reason": "not evaluated: no lab prefill (B1- needs wave 2, which was skipped by the §2.4 rule)",
                      "wpa": {"wpa": None, "n_pairs": label_summary["n_pairs"], "permutation_p": None,
                              "permutation_p_for_holm": 1.0, "underpowered": True, "status": "not evaluated"},
                      "auroc": None, "auroc_ci": None, "permutation_p": 1.0, "metrics": None,
                      "best_control": max(((k, v[RANK]) for k, v in controls.items()), key=lambda kv: kv[1])})
        res[arm] = r

    # Holm (§5 item 6): separately for within-problem p and row-permutation p; not evaluated -> 1.0
    wp_holm = pe.holm({a: res[a]["wpa"]["permutation_p_for_holm"] for a in REG_ORDER})
    pp_holm = pe.holm({a: (res[a]["permutation_p"] if res[a]["evaluated"] else 1.0) for a in REG_ORDER})
    for a in REG_ORDER:
        res[a]["wp_p_holm"] = wp_holm[a]
        res[a]["perm_p_holm"] = pp_holm[a]
        res[a]["gate"] = go_gate(res[a], res[a]["best_control"][1]) if res[a]["evaluated"] else {
            "passed": False, "reasons": [res[a]["reason"]], "rule": "prereg-sub2 §7 (all required)"}

    # report-only family (§5 item 7)
    report = {}
    s_or = d["S_ORACLE-acc"].to_numpy(dtype=float)
    report["ORACLE-acc"] = {**score_arm(s_or, None, y, groups, model_ids),
                            "spearman_max_drop": spearman(solved["S_ORACLE-acc"].to_numpy(dtype=float), md_solved),
                            "note": "shares samples with the label; difficulty / base-pass-rate reference, never ships"}
    s_c4 = d["S_C4"].to_numpy(dtype=float)
    c4 = score_arm(s_c4, taus["C4"], y, groups, model_ids)
    c4.pop("pred")
    c4["tau"] = taus["C4"]
    c4["spearman_max_drop"] = spearman(solved["S_C4"].to_numpy(dtype=float), md_solved)
    report["C4"] = c4
    ro_holm = pe.holm({k: report[k]["wpa"]["permutation_p_for_holm"] for k in ("ORACLE-acc", "C4")})
    for k, v in ro_holm.items():
        report[k]["wp_p_holm_report_family"] = v
    report["PM"] = {a: res[a].get("problem_mean_control") for a in REG_ORDER}

    # outputs
    created = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    feat_sha = hashlib.sha256(_lf(LAB_CSV.read_bytes())).hexdigest()
    for a in REG_ORDER:
        out = WORK / "experiments" / RUN_IDS[a]
        if (out / "results.json").exists() and not args.overwrite:
            raise SystemExit(f"{out / 'results.json'} exists; pass --overwrite")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    arms_summary = {}
    for a in REG_ORDER:
        r = res[a]
        out = WORK / "experiments" / RUN_IDS[a]
        out.mkdir(parents=True, exist_ok=True)
        pred = r.pop("pred", None)
        pd.DataFrame({"model_id": model_ids, "lab_id": groups, "is_robust": y, "score": d[f"S_{a}"].to_numpy(dtype=float),
                      "pred": pred if pred is not None else np.full(len(y), np.nan)}).to_csv(
            out / "oof_predictions.csv", index=False, lineterminator="\n")
        ctrl = dict(controls)
        if r["evaluated"]:
            ctrl["random_label_per_problem"] = {RANK: r["rlpp"][f"{RANK}_mean"], "draws": N_RLPP}
        doc = {
            "schema_version": 1, "exp_id": RUN_IDS[a], "created": created, "agent": AGENT,
            "description": (f"Sub2 arm {a} on lab-v1 (frozen tau {r['tau']:+.4f}, frozen E1 normalizers; nothing fitted on the lab); "
                            f"lab is single-class ({n_rob} robust / {n_non} non-robust), {r['wpa']['n_pairs']} pairs: "
                            "pb-acc here = share predicted robust, not a robustness score"),
            "tags": ["small-track", "prereg-sub2", "lab-v1", "E1", "fixed-tau", "underpowered" if r["wpa"]["underpowered"] else "powered"],
            "features_file": "SIDDHANT_WORK/features/lab_v1.csv", "features_sha256": feat_sha,
            "feature_columns": [f"score_{a}"], "n_rows": int(len(y)), "n_problems": int(len(np.unique(groups))),
            "n_dropped_unlabeled": int(len(df_all) - len(d)), "label_positive_rate": float(y.mean()),
            "cv": {"scheme": "none: frozen train tau applied to held-out lab problems (no lab fitting)", "grouping": "lab_id"},
            "model": {"kind": "prereg-sub2 fixed-sign threshold", "arm": a, "sign": r["sign"], "tau_full": r["tau"],
                      "normalizers": "constants.json normalizers.trace (§3.4)"},
            "evaluated": r["evaluated"],
            "metrics": r["metrics"], "ci": r.get("ci", {}), "controls": ctrl,
            "best_control": {"name": r["best_control"][0], RANK: r["best_control"][1]},
            "permutation_p": r["permutation_p"], "permutation_p_holm": r["perm_p_holm"], "n_permutations": N_ROW_PERM,
            "wpa": {**r["wpa"], "permutation_p_holm": r["wp_p_holm"]},
            "random_label_per_problem": r.get("rlpp"), "problem_mean_control": r.get("problem_mean_control"),
            "per_config": r.get("per_model"), "within_model_check": r.get("within_model"),
            "spearman_max_drop": r.get("spearman_max_drop"), "auroc_ci": r.get("auroc_ci"),
            "gate": {**r["gate"], "wpa_passed": None if r["wpa"]["wpa"] is None else r["wpa"]["wpa"] >= 0.65},
            "evidence_label": f"lab-v1 (our D/R variants on MATH-500 L5), n_pairs = {r['wpa']['n_pairs']}",
            "prereg": {"frozen_sha256": prereg_sha, "constants_sha256": pins["experiments/PREREG-SUB2/constants.json"]},
        }
        if not r["evaluated"]:
            doc["reason"] = r["reason"]
        (out / "results.json").write_text(json.dumps(doc, indent=2, default=float), encoding="utf-8", newline="\n")
        arms_summary[a] = {
            "run": RUN_IDS[a], "evaluated": r["evaluated"], "sign": r["sign"], "tau": r["tau"],
            "n_pairs": r["wpa"]["n_pairs"], "n_mixed_problems": r["wpa"].get("n_mixed_problems", 0),
            "wpa": r["wpa"]["wpa"], "wp_p": r["wpa"]["permutation_p"], "wp_p_holm": r["wp_p_holm"],
            "underpowered": r["wpa"]["underpowered"], "auroc": r["auroc"], "auroc_ci": r["auroc_ci"],
            "pb_acc": r["metrics"][RANK] if r["metrics"] else None,
            "pb_acc_ci": (r.get("ci") or {}).get(RANK),
            "accuracy": r["metrics"]["accuracy"] if r["metrics"] else None,
            "class_balanced_pb_acc": r["metrics"]["class_balanced_pb_acc"] if r["metrics"] else None,
            "predicted_true_share": r["metrics"]["predicted_positive_rate"] if r["metrics"] else None,
            "perm_p": r["permutation_p"], "perm_p_holm": r["perm_p_holm"],
            "best_control": {"name": r["best_control"][0], RANK: r["best_control"][1]},
            "rlpp_mean": (r.get("rlpp") or {}).get(f"{RANK}_mean"), "selectivity": (r.get("rlpp") or {}).get("selectivity"),
            "problem_mean_pb_acc": (r.get("problem_mean_control") or {}).get(RANK),
            "per_model": r.get("per_model"), "within_model": r.get("within_model"),
            "spearman_max_drop": r.get("spearman_max_drop"),
            "gate_passed": r["gate"]["passed"], "gate_reasons": r["gate"]["reasons"],
        }
    summary = {
        "schema": "prereg-sub2 lab eval v1", "created": created, "agent": AGENT,
        "prereg_sha256": prereg_sha, "a1_pins_checked": pins, "lab_features_sha256": feat_sha,
        "n_rows": int(len(df_all)), "n_labelled": int(len(d)), "n_robust": n_rob, "n_nonrobust": n_non,
        "label_counts": {k: int((df_all["label"] == k).sum()) for k in ("robust", "non-robust", "null", "unsolved")},
        "per_model_labels": label_summary["per_model"], "missing_rows": label_summary["missing_rows"],
        "n_problems": int(df_all["lab_id"].nunique()), "n_pairs": label_summary["n_pairs"],
        "n_mixed_problems": label_summary["n_mixed_problems"],
        "mixed_label_problem_rate": label_summary["mixed_label_problem_rate"],
        "informative": informative, "underpowered": label_summary["n_pairs"] < MIN_PAIRS,
        "b1_evaluated": label_summary["b1_evaluated"],
        "spend_usd": {"wave1_RUN-S-039": 2.85, "wave2_RUN-S-040": "skipped by §2.4 rule (wave 1 > $2.50)", "this_step": 0.0},
        "controls": controls, "best_lab_control_excl_rlpp": max(((k, v[RANK]) for k, v in controls.items()), key=lambda kv: kv[1]),
        "holm": {"shippable_within_problem": wp_holm, "shippable_row_perm": pp_holm, "report_only_within_problem": ro_holm},
        "arms": arms_summary,
        "report_only": json.loads(json.dumps(report, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))),
        "runtime_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8", newline="\n")

    print(f"\n*** n_pairs = {summary['n_pairs']} (mixed problems {summary['n_mixed_problems']}); "
          f"{'UNDERPOWERED: every arm is underpowered' if summary['underpowered'] else 'powered'} ***")
    print("controls: " + ", ".join(f"{k} {v[RANK]:.3f}" for k, v in controls.items()))
    for a in REG_ORDER:
        s = arms_summary[a]
        if not s["evaluated"]:
            print(f"  {a:10s} {s['run']}  NOT EVALUATED (no lab prefill); Holm p 1.0; gate FAIL")
            continue
        print(f"  {a:10s} {s['run']}  pb-acc {s['pb_acc']:.3f} acc {s['accuracy']:.3f} cb {s['class_balanced_pb_acc']:.3f} "
              f"predTrue {s['predicted_true_share']:.3f}  WPA {s['wpa']} [{s['n_pairs']}]  AUROC {s['auroc']}  "
              f"perm p {s['perm_p']:.4f} (Holm {s['perm_p_holm']:.4f})  gate {'PASS' if s['gate_passed'] else 'FAIL'}")
    print(f"wrote {OUT_DIR / 'summary.json'} and results.json for {', '.join(RUN_IDS.values())} ({summary['runtime_seconds']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
