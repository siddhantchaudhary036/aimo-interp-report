#!/usr/bin/env python3
"""Write the REC-S-004 floor feature files for the grouped-cv-benchmark skill.

floor_small.csv: 37 small-model rows. floor_all.csv: all 82 rows (descriptive only).
Columns: problem (exact text), family_text (canonical text of the base problem; use it as
--group-col so numeric variants of one problem never sit on both sides of a fold),
family_id, model_id, reasoning_effort, is_robust, max_drop, f_const = 0.

Run from the repo root:  uv run python SIDDHANT_WORK/tools/build_floor_features.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

WORK = Path(__file__).resolve().parents[1]
SRC = WORK / "data" / "train-main-v2" / "rows.parquet"
OUT = WORK / "features"
COLS = ["problem", "family_text", "family_id", "model_id", "reasoning_effort", "is_robust", "max_drop"]


def main() -> int:
    frame = pd.read_parquet(SRC)[COLS].copy()
    frame["f_const"] = 0.0
    OUT.mkdir(parents=True, exist_ok=True)
    small = frame[frame["model_id"] != "openai/gpt-oss-120b"]
    assert len(frame) == 82 and len(small) == 37
    frame.to_csv(OUT / "floor_all.csv", index=False)
    small.to_csv(OUT / "floor_small.csv", index=False)
    print(f"wrote {OUT / 'floor_all.csv'} ({len(frame)}) and {OUT / 'floor_small.csv'} ({len(small)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
