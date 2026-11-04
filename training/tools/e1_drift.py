#!/usr/bin/env python3
"""Label-free check: do RA's E1 features drift between train-main-v2 and new problems? **Agent: Siddhant's agent**. CPU, $0.

Per model, compares the E1 case features `wait` and `ansminp` (K4 x cap 4,096, features_v2) across four
pools, without reading any robustness label:
  train  - features/train_e1.csv (37 train-main-v2 rows; the pool RA's frozen normalizers came from)
  lab    - features/lab_v1.csv (17 MATH L5 rows, lab-v1)
  smoke  - features/cc_v1/smoke chunks (8 olympiad-level problems), case features from the stored
           per-sample `prims4096` via features_v2.case_features; Meghna's frozen held-out problems are
           reported separately and kept out of the "new" pool
  val    - the 14 Codabench Small val cases, raw features parsed from small-v3-1's ingestion stdout
For each pool: mean / sd of the raw feature and its mean z under the frozen prereg-sub2 normalizers. A
mean |z| near 1 or more on new problems means the 37-row normalizers do not transfer (RA then acts as a
per-model constant).

  .venv\\Scripts\\python.exe SIDDHANT_WORK/tools/e1_drift.py
Writes SIDDHANT_WORK/experiments/E1-DRIFT/drift.json.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
import statistics as st
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
ROOT = WORK.parent
sys.path.insert(0, str(WORK / "v2"))
import features_v2 as fv  # noqa: E402

MODELS = ("Qwen/Qwen3.5-4B", "Skywork/Skywork-OR1-Math-7B", "allenai/Olmo-3-7B-Think",
          "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B")
FEATS = ("wait", "ansminp")
CONSTS = WORK / "experiments" / "PREREG-SUB2" / "constants.json"
FROZEN = ROOT / "MEGHNA_WORK" / "experiments" / "03-label-lab" / "frozen_problems.csv"
VAL_LOG = WORK / "SUBMISSION_LOGS" / "small-v3-1-small" / "ingestion_stdout.txt"
CC_POOL = WORK / "data" / "cc-v1" / "problems.jsonl"


def _f(x):
    try:
        v = float(x)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


def pools() -> dict:
    out = {m: {"train": [], "lab": [], "smoke_new": [], "smoke_heldout": [], "val": []} for m in MODELS}
    for r in csv.DictReader(open(WORK / "features" / "train_e1.csv", encoding="utf-8")):
        out[r["model_id"]]["train"].append({k: _f(r[k]) for k in FEATS})
    for r in csv.DictReader(open(WORK / "features" / "lab_v1.csv", encoding="utf-8")):
        out[r["model_id"]]["lab"].append({k: _f(r[k]) for k in FEATS})
    frozen = {r["problem_id"] for r in csv.DictReader(open(FROZEN, encoding="utf-8"))} if FROZEN.exists() else set()
    held = set()
    for l in CC_POOL.read_text(encoding="utf-8").splitlines():
        if l.strip():
            p = json.loads(l)
            if hashlib.sha256(p["problem"].encode("utf-8")).hexdigest()[:16] in frozen:
                held.add(p["cc_id"])
    by_case: dict = {}
    for f in sorted((WORK / "features" / "cc_v1" / "smoke").rglob("chunk_*.jsonl.gz")):
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for s in [json.loads(x) for x in fh if x.strip()][1:]:
                by_case.setdefault((s["model_id"], s["cc_id"]), []).append(s)
    for (m, cid), ss in by_case.items():
        prims = [s["prims4096"] for s in sorted(ss, key=lambda s: s["k"])]
        feats = fv.case_features(prims)
        out[m]["smoke_heldout" if cid in held else "smoke_new"].append({k: _f(feats.get(k)) for k in FEATS})
    pat = re.compile(r"\[small-v3-1\] case model_id=(\S+) .*? wait=(\S+) ansminp=(\S+)")
    for line in VAL_LOG.read_text(encoding="utf-8").splitlines():
        m = pat.search(line)
        if m:
            out[m.group(1)]["val"].append({"wait": _f(m.group(2)), "ansminp": _f(m.group(3))})
    return out, sorted(held)


def main() -> int:
    norms = json.loads(CONSTS.read_text(encoding="utf-8"))["normalizers"]["trace"]
    data, held = pools()
    rep = {"heldout_smoke_cc_ids": held, "models": {}}
    print(f"frozen held-out problems in the smoke (kept out of 'new'): {held}")
    print(f"{'model':10s} {'feat':8s} {'pool':14s} {'n':>3s} {'mean':>8s} {'sd':>7s} {'mean z (frozen norm)':>21s}")
    for m in MODELS:
        rep["models"][m] = {}
        for f in FEATS:
            mu, sd = norms[m][f]["mean"], norms[m][f]["std"]
            rep["models"][m][f] = {"frozen_norm": {"mean": mu, "std": sd}}
            for pool, rows in data[m].items():
                v = [r[f] for r in rows if r[f] is not None]
                if not v:
                    continue
                zs = [(x - mu) / sd for x in v]
                e = {"n": len(v), "mean": round(st.mean(v), 4), "sd": round(st.stdev(v), 4) if len(v) > 1 else None,
                     "mean_z": round(st.mean(zs), 2)}
                rep["models"][m][f][pool] = e
                print(f"{m.split('/')[1][:10]:10s} {f:8s} {pool:14s} {e['n']:3d} {e['mean']:8.3f} "
                      f"{(e['sd'] if e['sd'] is not None else float('nan')):7.3f} {e['mean_z']:21.2f}")
    out = WORK / "experiments" / "E1-DRIFT"
    out.mkdir(parents=True, exist_ok=True)
    (out / "drift.json").write_text(json.dumps(rep, indent=1), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
