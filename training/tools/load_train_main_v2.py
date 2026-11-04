#!/usr/bin/env python3
"""Download aimo-interp/train-main-v2 and write the derived files (REC-S-004).

Outputs (SIDDHANT_WORK/data/train-main-v2/, gitignored):
  rows.parquet, rows.jsonl     all 82 rows + problem_hash (sha1(problem)[:12], as cv_benchmark),
                               family_id (base problem; 28) and family_text (canonical variant)
  rows_small.jsonl             37 rows of the 4 small models
  cases_small/input/cases.jsonl, cases_small/reference/labels.jsonl   local eval set

Asserts the counts on the dataset card so a silent dataset change fails loudly.
Run from the repo root:  uv run python SIDDHANT_WORK/tools/load_train_main_v2.py
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

WORK = Path(__file__).resolve().parents[1]
OUT = WORK / "data" / "train-main-v2"
REPO_ID = "aimo-interp/train-main-v2"

SMALL_MODELS = [
    "Qwen/Qwen3.5-4B",
    "Skywork/Skywork-OR1-Math-7B",
    "allenai/Olmo-3-7B-Think",
    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
]
# robust / non-robust / null per small config (.kiro/steering/01-current-facts.md)
EXPECTED_SMALL = {
    "Qwen/Qwen3.5-4B": (8, 4, 2),
    "Skywork/Skywork-OR1-Math-7B": (2, 1, 0),
    "allenai/Olmo-3-7B-Think": (7, 2, 1),
    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B": (7, 3, 0),
}


def problem_hash(text: str) -> str:
    return hashlib.sha1(str(text).encode("utf-8")).hexdigest()[:12]


# The card's "28 problems" are base problems. Several were given to different models as
# numeric variants (other constants), so the parquet has 36 distinct texts. The family key
# is the first 60 characters of the whitespace-normalized text; it yields exactly 28
# families, and `family_sanity` checks it against a character TF-IDF similarity.
FAMILY_PREFIX = 60


def family_key(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()[:FAMILY_PREFIX]


def family_sanity(frame: pd.DataFrame) -> dict:
    """Min within-family and max cross-family cosine (char 3-5 grams) over distinct texts."""
    texts = frame.drop_duplicates("problem")[["problem", "family_id"]].reset_index(drop=True)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    sim = cosine_similarity(vec.fit_transform(texts["problem"]))
    fam = texts["family_id"].to_numpy()
    same = (fam[:, None] == fam[None, :]) & ~np.eye(len(fam), dtype=bool)
    cross = fam[:, None] != fam[None, :]
    return {
        "n_texts": int(len(texts)),
        "min_within_family_cosine": float(sim[same].min()) if same.any() else None,
        "max_cross_family_cosine": float(sim[cross].max()),
    }


def label_of(value):
    """Return True/False/None from the raw is_robust cell."""
    if value is None or (isinstance(value, float) and pd.isna(value)) or value is pd.NA:
        return None
    return bool(value)


def load_raw() -> pd.DataFrame:
    local = Path(snapshot_download(REPO_ID, repo_type="dataset"))
    files = sorted(p for p in local.rglob("*.parquet"))
    if files:
        frame = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    else:
        jsonl = sorted(local.rglob("*.jsonl"))
        if not jsonl:
            raise SystemExit(f"no parquet/jsonl data files under {local}")
        frame = pd.concat([pd.read_json(p, lines=True) for p in jsonl], ignore_index=True)
    print(f"source: {local} ({len(files) or 'jsonl'} file(s))")
    return frame


def counts(frame: pd.DataFrame) -> tuple[int, int, int]:
    labels = frame["label"]
    return int((labels == True).sum()), int((labels == False).sum()), int(labels.isna().sum())  # noqa: E712


def main() -> int:
    frame = load_raw()
    required = ["model_id", "reasoning_effort", "problem", "is_robust", "max_drop"]
    missing = [c for c in required if c not in frame.columns]
    assert not missing, f"missing columns: {missing}; have {list(frame.columns)}"
    frame = frame[required + [c for c in frame.columns if c not in required]].copy()
    frame["label"] = pd.Series([label_of(v) for v in frame["is_robust"]], dtype="object")
    frame["problem_hash"] = frame["problem"].map(problem_hash)
    frame["family_id"] = frame["problem"].map(lambda t: problem_hash(family_key(t)))
    # canonical text per family = the longest variant text (stable choice; used only by the
    # problem-text TF-IDF control when grouping by family)
    canon = (frame.drop_duplicates("problem").sort_values(["family_id", "problem"])
             .assign(_len=lambda d: d["problem"].str.len())
             .sort_values(["family_id", "_len", "problem"], ascending=[True, False, True])
             .drop_duplicates("family_id").set_index("family_id")["problem"])
    frame["family_text"] = frame["family_id"].map(canon)

    n_rows, n_texts, n_fam = len(frame), frame["problem"].nunique(), frame["family_id"].nunique()
    r, nr, nl = counts(frame)
    print(f"all: {n_rows} rows / {n_fam} problem families / {n_texts} distinct texts; "
          f"robust {r} / non-robust {nr} / null {nl}")
    assert (n_rows, n_fam, r, nr, nl) == (82, 28, 52, 19, 11), "train card counts changed"
    assert n_texts == 36, f"expected 36 distinct problem texts, got {n_texts}"
    sanity = family_sanity(frame)
    print(f"family sanity (char TF-IDF): {sanity}")
    assert sanity["min_within_family_cosine"] > sanity["max_cross_family_cosine"], \
        "family key disagrees with text similarity"

    small = frame[frame["model_id"].isin(SMALL_MODELS)].reset_index(drop=True)
    for model, expected in EXPECTED_SMALL.items():
        got = counts(small[small["model_id"] == model])
        print(f"  {model:<42} robust/non-robust/null {got}")
        assert got == expected, f"{model}: expected {expected}, got {got}"
    assert len(small) == 37 and small["label"].notna().sum() == 34
    assert set(small["reasoning_effort"].astype(str)) == {"default"}, "small rows must be effort=default"
    print(f"small: {len(small)} rows ({int(small['label'].notna().sum())} labeled) / "
          f"{small['family_id'].nunique()} families / {small['problem'].nunique()} distinct texts")

    OUT.mkdir(parents=True, exist_ok=True)
    out = frame.drop(columns=["label"]).copy()
    out["is_robust"] = frame["label"]
    out.to_parquet(OUT / "rows.parquet", index=False)
    out.to_json(OUT / "rows.jsonl", orient="records", lines=True, force_ascii=False)
    small_out = out[out["model_id"].isin(SMALL_MODELS)].reset_index(drop=True)
    small_out.to_json(OUT / "rows_small.jsonl", orient="records", lines=True, force_ascii=False)

    cases_dir, ref_dir = OUT / "cases_small" / "input", OUT / "cases_small" / "reference"
    cases_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)
    with (cases_dir / "cases.jsonl").open("w", encoding="utf-8") as cases, \
            (ref_dir / "labels.jsonl").open("w", encoding="utf-8") as labels:
        for i, row in small_out.iterrows():
            case_id = f"small-{i:03d}-{row['problem_hash']}"
            cases.write(json.dumps({
                "id": case_id, "model_id": row["model_id"],
                "reasoning_effort": "default", "problem": row["problem"],
            }, ensure_ascii=False) + "\n")
            if row["is_robust"] is not None:
                labels.write(json.dumps({"id": case_id, "is_robust": bool(row["is_robust"])}) + "\n")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
