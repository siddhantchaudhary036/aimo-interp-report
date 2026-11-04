#!/usr/bin/env python3
"""Label-structure analysis of train-main-v2 (REC-S-019).

Counts how much within-problem signal the training labels can carry:
  * mixed-label problems and (robust, non-robust) pairs on the same problem, for the
    small-track subset (gate-relevant) and all 71 labeled rows (descriptive only);
  * two notions of "same problem": the exact text (strict; what WPA uses) and the problem
    family (numeric variants of one base problem, see load_train_main_v2.family_key);
  * a concordance permutation test: do labels agree within a problem more than the models'
    base rates alone would give (shuffle within config, 10,000 draws, seed 0)?
  * the exact within-problem permutation null of WPA for a score with no ties. Under that
    null each problem's concordant-pair count is a Mann-Whitney U, independent of the score,
    so the convolution gives the smallest achievable p and the WPA needed for p < 0.10/0.05.

Pre-registered cut (to-try.md REC-S-019, fixed before counting): fewer than 15 strict
small-track pairs => wpa_underpowered = true, and pb-acc carries equal weight.

Run from the repo root:
  uv run python SIDDHANT_WORK/tools/label_structure.py --exp-id RUN-S-006
"""

from __future__ import annotations

import argparse
import itertools
import json
from datetime import datetime
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path(__file__).resolve().parents[1]
DATA = WORK / "data" / "train-main-v2" / "rows.parquet"
GPT_OSS = "openai/gpt-oss-120b"
UNDERPOWERED_CUT = 15


def u_distribution(n_pos: int, n_neg: int) -> np.ndarray:
    """Exact null pmf of the concordant-pair count when n_pos labels are placed at random on
    n_pos + n_neg distinct ranks (Mann-Whitney U). Index = U."""
    n = n_pos + n_neg
    counts = np.zeros(n_pos * n_neg + 1)
    for pos in itertools.combinations(range(n), n_pos):
        pos_set = set(pos)
        # U = number of (pos, neg) pairs with pos ranked above neg
        u = sum(1 for p in pos for q in range(n) if q not in pos_set and p > q)
        counts[u] += 1
    return counts / comb(n, n_pos)


def wpa_null(groups: list[tuple[int, int]]) -> dict:
    """Convolve per-problem U pmfs. Returns min p and critical WPA values (one-sided)."""
    pmf = np.array([1.0])
    total = 0
    for n_pos, n_neg in groups:
        pmf = np.convolve(pmf, u_distribution(n_pos, n_neg))
        total += n_pos * n_neg
    if total == 0:
        return {"n_pairs": 0}
    wpa_values = np.arange(len(pmf)) / total
    upper_tail = np.cumsum(pmf[::-1])[::-1]  # P(U >= u)

    def critical(alpha: float):
        ok = np.flatnonzero(upper_tail <= alpha)
        return float(wpa_values[ok[0]]) if len(ok) else None

    return {
        "n_pairs": int(total),
        "min_achievable_p": float(pmf[-1]),
        "wpa_needed_p_lt_0.10": critical(0.10),
        "wpa_needed_p_lt_0.05": critical(0.05),
        "null_sd_of_wpa": float(np.sqrt((pmf * (wpa_values - 0.5) ** 2).sum())),
    }


def pair_table(frame: pd.DataFrame, key: str) -> pd.DataFrame:
    """All same-key (robust, non-robust) pairs with their type."""
    rows = []
    for k, g in frame.groupby(key):
        pos, neg = g[g["label"] == 1], g[g["label"] == 0]
        for _, a in pos.iterrows():
            for _, b in neg.iterrows():
                both_oss = a["model_id"] == GPT_OSS and b["model_id"] == GPT_OSS
                rows.append({
                    key: k,
                    "robust": f"{a['model_id']}|{a['reasoning_effort']}",
                    "non_robust": f"{b['model_id']}|{b['reasoning_effort']}",
                    "type": "cross-effort" if both_oss else "cross-model",
                    "same_text": a["problem"] == b["problem"],
                })
    return pd.DataFrame(rows, columns=[key, "robust", "non_robust", "type", "same_text"])


def summarize(frame: pd.DataFrame, key: str) -> dict:
    lab = frame[frame["label"].notna()]
    per = lab.groupby(key)["label"].agg(n="size", n_pos="sum")
    per["n_neg"] = per["n"] - per["n_pos"]
    mixed = per[(per["n_pos"] > 0) & (per["n_neg"] > 0)]
    pairs = pair_table(lab, key)
    out = {
        "n_groups_labeled": int(len(per)),
        "n_groups_with_2plus_labeled_rows": int((per["n"] >= 2).sum()),
        "n_mixed_groups": int(len(mixed)),
        "n_all_robust_groups": int((per["n_neg"] == 0).sum()),
        "n_all_nonrobust_groups": int((per["n_pos"] == 0).sum()),
        "rows_in_mixed_groups": int(mixed["n"].sum()),
        "n_pairs": int(len(pairs)),
        "n_pairs_cross_model": int((pairs["type"] == "cross-model").sum()),
        "n_pairs_cross_effort": int((pairs["type"] == "cross-effort").sum()),
        "n_pairs_different_text": int((~pairs["same_text"]).sum()) if len(pairs) else 0,
        "mixed_group_sizes": [[int(a), int(b)] for a, b in zip(mixed["n_pos"], mixed["n_neg"])],
        "wpa_null": wpa_null([(int(a), int(b)) for a, b in zip(mixed["n_pos"], mixed["n_neg"])]),
        "pairs_by_config": (pairs.groupby(["robust", "non_robust"]).size()
                            .rename("n").reset_index().to_dict("records")) if len(pairs) else [],
    }
    return out


def concordance_test(lab: pd.DataFrame, key: str, n_perm: int, seed: int) -> dict:
    """Is robustness a problem-level property? Count mixed groups, then shuffle labels within
    each config (keeps every model's base rate, breaks the problem link) and report
    P(mixed groups <= observed). Small p => labels agree within problems more than chance."""
    rng = np.random.default_rng(seed)
    keys = lab[key].to_numpy()
    cfg = lab["config"].to_numpy()
    y = lab["label"].to_numpy(dtype=int)
    multi = [np.flatnonzero(keys == k) for k in np.unique(keys) if (keys == k).sum() >= 2]

    def n_mixed(labels):
        return sum(1 for idx in multi if 0 < labels[idx].sum() < len(idx))

    observed = n_mixed(y)
    by_cfg = [np.flatnonzero(cfg == c) for c in np.unique(cfg)]
    null = np.empty(n_perm, dtype=int)
    for i in range(n_perm):
        yp = y.copy()
        for idx in by_cfg:
            yp[idx] = rng.permutation(y[idx])
        null[i] = n_mixed(yp)
    return {
        "groups_with_2plus_rows": len(multi), "observed_mixed": int(observed),
        "null_mean_mixed": float(null.mean()),
        "p_mixed_le_observed": float(((null <= observed).sum() + 1) / (n_perm + 1)),
        "n_perm": n_perm, "seed": seed, "shuffle": "labels within config (model|effort)",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-id", required=True)
    args = ap.parse_args()

    frame = pd.read_parquet(DATA)
    frame["label"] = frame["is_robust"].map(lambda v: None if v is None or pd.isna(v) else int(bool(v)))
    frame["config"] = frame["model_id"] + "|" + frame["reasoning_effort"]
    small = frame[frame["model_id"] != GPT_OSS]

    assert len(frame) == 82 and frame["family_id"].nunique() == 28
    assert (frame["label"] == 1).sum() == 52 and (frame["label"] == 0).sum() == 19
    assert frame["label"].isna().sum() == 11 and len(small) == 37

    per_config = (frame.assign(lbl=frame["label"].map({1: "robust", 0: "non_robust"}).fillna("null"))
                  .groupby(["config", "lbl"]).size().unstack(fill_value=0))
    nulls = frame[frame["label"].isna()].groupby("family_id").size()
    small_lab = small[small["label"].notna()]
    models_per_family = small_lab.groupby("family_id")["model_id"].nunique()
    models_per_text = small_lab.groupby("problem")["model_id"].nunique()

    result = {
        "exp_id": args.exp_id,
        "created": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "agent": "Siddhant's agent",
        "description": "label structure of train-main-v2: mixed problems, within-problem pairs, WPA power",
        "source": "aimo-interp/train-main-v2 (82 rows, 28 families, 36 distinct texts)",
        "totals": {
            "rows": int(len(frame)), "families": int(frame["family_id"].nunique()),
            "distinct_texts": int(frame["problem"].nunique()),
            "robust": int((frame["label"] == 1).sum()), "non_robust": int((frame["label"] == 0).sum()),
            "null": int(frame["label"].isna().sum()),
            "families_with_numeric_variants": int((frame.groupby("family_id")["problem"].nunique() > 1).sum()),
        },
        "per_config": {cfg: {k: int(v) for k, v in row.items()} for cfg, row in per_config.iterrows()},
        "nulls_per_family": {k: int(v) for k, v in nulls.items()},
        "small": {
            "rows": int(len(small)), "labeled": int(len(small_lab)),
            "families": int(small["family_id"].nunique()), "distinct_texts": int(small["problem"].nunique()),
            "families_shared_by_2plus_small_models_labeled": int((models_per_family >= 2).sum()),
            "texts_shared_by_2plus_small_models_labeled": int((models_per_text >= 2).sum()),
            "strict_same_text": summarize(small, "problem"),
            "family": summarize(small, "family_id"),
            "concordance_strict": concordance_test(small_lab, "problem", 10000, 0),
            "concordance_family": concordance_test(small_lab, "family_id", 10000, 0),
        },
        "all_descriptive": {
            "strict_same_text": summarize(frame, "problem"),
            "family": summarize(frame, "family_id"),
        },
    }
    strict_pairs = result["small"]["strict_same_text"]["n_pairs"]
    result["wpa_underpowered"] = bool(strict_pairs < UNDERPOWERED_CUT)
    result["underpowered_rule"] = f"strict small-track pairs < {UNDERPOWERED_CUT} (pre-registered in REC-S-019)"

    out_dir = WORK / "experiments" / args.exp_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "label_structure.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    pair_table(small[small["label"].notna()], "family_id").to_csv(out_dir / "small_pairs_family.csv", index=False)

    s, sf = result["small"]["strict_same_text"], result["small"]["family"]
    a = result["all_descriptive"]["strict_same_text"]
    print(f"[{args.exp_id}] totals {result['totals']}")
    print(f"  SMALL strict (same text): mixed problems {s['n_mixed_groups']}, pairs {s['n_pairs']}; "
          f"WPA null {s['wpa_null']}")
    print(f"  SMALL family:             mixed problems {sf['n_mixed_groups']}, pairs {sf['n_pairs']} "
          f"({sf['n_pairs_different_text']} across numeric variants); WPA null {sf['wpa_null']}")
    print(f"  ALL strict (descriptive): mixed {a['n_mixed_groups']}, pairs {a['n_pairs']} "
          f"(cross-model {a['n_pairs_cross_model']}, cross-effort {a['n_pairs_cross_effort']})")
    print(f"  SMALL concordance strict: {result['small']['concordance_strict']}")
    print(f"  SMALL concordance family: {result['small']['concordance_family']}")
    print(f"  wpa_underpowered = {result['wpa_underpowered']}  -> {out_dir / 'label_structure.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
