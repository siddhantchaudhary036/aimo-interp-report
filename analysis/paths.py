"""Input and output paths for the analysis scripts, in both layouts (revision, 2026-11-26).

- Working repo: these scripts live in SIDDHANT_WORK/writeup/analysis/ and read writeup/out/, MEGHNA_WORK/ and
  SIDDHANT_WORK/data/.
- Released archive (supplementary zip / public release): analysis/ sits next to outputs/, clean_lab/, dev_split/,
  robustlabel/ and training/.

Scripts that need inputs we do not release (raw feature chunks, residual states, the leaked dev problem texts, the
Codabench ingestion log) call `need()`, which stops with a message naming the missing input. Their outputs are
shipped in outputs/.
"""
from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                      # writeup/ in the repo; the archive root in the release
RELEASE = (ROOT / "outputs").is_dir() and not (ROOT / "out").is_dir()
OUT = ROOT / ("outputs" if RELEASE else "out")
ROBUSTLABEL = ROOT / "robustlabel"
FIG = ROOT / ("figures" if RELEASE else "paper/figures")
TABLES = ROOT / ("tables" if RELEASE else "paper")

if RELEASE:
    WORK = REPO = None
    LAB_LABELS = ROOT / "clean_lab" / "labels.csv"
    DEV_SPLIT = ROOT / "dev_split" / "development_split.csv"      # not released (leaked problems); see DEV_COUNTS
    DEV_COUNTS = ROOT / "dev_split" / "dev_counts.csv"            # ids, per-condition correct counts, labels
    CASES_DEV = ROOT / "dev_split" / "dev_ids_labels_scores.csv"
    TRAIN_MAX_DROP = ROOT / "training" / "data" / "train_small_max_drop.csv"
    RETEST_RAW = ROOT / "clean_lab" / "test_retest_samples"
    TOOLS = ROOT / "training" / "tools"
    JUDGE = ROOT / "judge"
else:
    WORK = ROOT.parent                  # SIDDHANT_WORK/
    REPO = WORK.parent                  # getting-started/
    LAB_LABELS = REPO / "MEGHNA_WORK" / "experiments" / "03-label-lab" / "labels.csv"
    DEV_SPLIT = REPO / "MEGHNA_WORK" / "experiments" / "03-label-lab" / "development_split.csv"
    DEV_COUNTS = OUT / "dev_rows_mechanics.csv"
    CASES_DEV = OUT / "cases_dev.csv"
    TRAIN_MAX_DROP = WORK / "data" / "train-main-v2" / "rows_small.jsonl"
    RETEST_RAW = WORK / "data" / "modal" / "RUN-S-086"
    TOOLS = WORK / "tools"
    JUDGE = WORK / "judge"


def cases(name: str) -> Path:
    """Case table (one row per model x problem with every reader score) for 'train', 'lab' or 'dev'."""
    return CASES_DEV if name == "dev" else OUT / f"cases_{name}.csv"


def need(p: Path | None, what: str) -> Path:
    if p is None or not Path(p).exists():
        raise SystemExit(f"missing input: {p}\n  ({what}). This input is not in the released archive; the script's "
                         f"outputs are shipped in outputs/. See README, 'What runs from the archive'.")
    return Path(p)
