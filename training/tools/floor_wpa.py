#!/usr/bin/env python3
"""WPA of the REC-S-004 controls (stop-gap until wpa_eval.py / REC-S-018 lands).

For each control (always-true, config prior, problem-text TF-IDF), recompute its LOPO
P(robust) with the same estimators as cv_benchmark.py (imported, not copied), then score
within-problem paired accuracy: over same-problem (robust, non-robust) pairs, the share where
the robust row scores higher (ties 0.5). Pairs are counted two ways: exact same text
(strict) and same problem family (numeric variants of one base problem). The p value is the
exact one-sided within-problem permutation p (label_structure.u_distribution), valid for
untied scores only; with ties it is reported as None.

Writes <WORK>/experiments/<exp-id>/floor_wpa.json next to the cv_benchmark results.json.
Run from the repo root:
  uv run python SIDDHANT_WORK/tools/floor_wpa.py --features SIDDHANT_WORK/features/floor_small.csv --exp-id RUN-S-008
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

WORK = Path(__file__).resolve().parents[1]
REPO = WORK.parent
sys.path.insert(0, str(WORK / "tools"))
from label_structure import u_distribution  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "cv_benchmark", REPO / ".kiro" / "skills" / "grouped-cv-benchmark" / "scripts" / "cv_benchmark.py")
cvb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cvb)


def config_prior_proba(config, y, splits):
    onehot = pd.get_dummies(pd.Series(config)).to_numpy(dtype=float)
    proba = np.zeros(len(y))
    for tr, te in splits:
        est = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)
        proba[te] = cvb.fit_proba(est, onehot[tr], y[tr], onehot[te])
    return proba


def problem_text_proba(texts, y, splits):
    proba = np.zeros(len(y))
    for tr, te in splits:
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=5000)
        est = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)
        proba[te] = cvb.fit_proba(est, vec.fit_transform(texts[tr]), y[tr], vec.transform(texts[te]))
    return proba


def wpa(score, y, keys):
    hits, n, sizes, tied = 0.0, 0, [], False
    for k in np.unique(keys):
        idx = np.flatnonzero(keys == k)
        pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]
        if len(pos) and len(neg):
            sizes.append((len(pos), len(neg)))
            for a in pos:
                for b in neg:
                    n += 1
                    if score[a] > score[b]:
                        hits += 1
                    elif score[a] == score[b]:
                        hits += 0.5
                        tied = True
    if n == 0:
        return {"n_pairs": 0, "wpa": None, "p": None, "note": "undefined: no within-problem pairs"}
    observed = hits / n
    p = None
    if not tied:  # exact within-problem permutation p = P(U >= observed concordant pairs)
        pmf = np.array([1.0])
        for a, b in sizes:
            pmf = np.convolve(pmf, u_distribution(a, b))
        p = float(pmf[int(round(hits)):].sum())
    return {"n_pairs": n, "wpa": float(observed), "p": p, "any_ties": tied}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--exp-id", required=True)
    args = ap.parse_args()

    frame = pd.read_csv(REPO / args.features if not args.features.is_absolute() else args.features)
    frame["_label"] = frame["is_robust"].map(cvb.parse_label)
    frame = frame[frame["_label"].notna()].reset_index(drop=True)
    y = frame["_label"].astype(int).to_numpy()
    fam_text = frame["family_text"].astype(str).to_numpy()
    groups = np.array([hashlib.sha1(t.encode("utf-8")).hexdigest()[:12] for t in fam_text])
    config = (frame["model_id"] + "|" + frame["reasoning_effort"]).to_numpy()
    splits = cvb.make_splits(groups, 0, 0)  # LOPO by family, as RUN-S-007/-008

    scores = {
        "always_true": np.ones(len(y)),
        "config_prior": config_prior_proba(config, y, splits),
        # the control sees each row's own (variant) text, like the cv_benchmark control
        "problem_text": problem_text_proba(frame["problem"].astype(str).to_numpy(), y, splits),
    }
    out = {"exp_id": args.exp_id, "n_rows": int(len(y)), "grouping_for_cv": "family_text (LOPO)", "controls": {}}
    for name, s in scores.items():
        out["controls"][name] = {
            "strict_same_text": wpa(s, y, frame["problem"].astype(str).to_numpy()),
            "family": wpa(s, y, frame["family_id"].astype(str).to_numpy()),
        }
    path = WORK / "experiments" / args.exp_id / "floor_wpa.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for name, v in out["controls"].items():
        print(f"[{args.exp_id}] {name:<13} strict {v['strict_same_text']}  family {v['family']}")
    print(f"  wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
