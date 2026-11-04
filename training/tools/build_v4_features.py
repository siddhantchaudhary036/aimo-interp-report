#!/usr/bin/env python3
"""T5 + E1 features for small-v4 (prereg-v4 §2; REC-S-061). **Agent: Siddhant's agent**. CPU, $0, label-free.

train   : features/train_e1.csv (37 rows) + t5 from oracle_v1 traces k0..3, first 4,096 ids -> features/train_e4.csv
heldout : features/cc_v1/heldout/<sid>/chunk_*.jsonl.gz (RUN-S-063, K4 x cap 4,096) -> features/heldout_e4.csv
          case features = features_v2.case_features(prims4096) + t5 from the stored tok_ids
Decoding uses the local tokenizers (`runtime.load_tokenizer`, offline), as in build_train_e1_features.

  .venv\\Scripts\\python.exe SIDDHANT_WORK/tools/build_v4_features.py [--only train|heldout]
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path(__file__).resolve().parents[1]
for sub in ("v1", "v2", "v4"):
    sys.path.insert(0, str(WORK / sub))
import features_v2 as fv  # noqa: E402
import features_v4 as fv4  # noqa: E402
import runtime as rt  # noqa: E402

MODELS = ("Qwen/Qwen3.5-4B", "Skywork/Skywork-OR1-Math-7B", "allenai/Olmo-3-7B-Think",
          "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B")


def sid(m: str) -> str:
    return m.replace("/", "__")


def _decoder(m: str):
    tok, _ = rt.load_tokenizer(m)
    return lambda ids: tok.decode(list(ids), skip_special_tokens=False)


def train() -> pd.DataFrame:
    df = pd.read_csv(WORK / "features" / "train_e1.csv")
    t5 = {}
    for m in MODELS:
        d = WORK / "features" / "oracle_v1" / sid(m)
        with gzip.open(d / "samples.jsonl.gz", "rt", encoding="utf-8") as fh:
            recs = [json.loads(l) for l in fh if l.strip()]
        z = np.load(d / "traces.npz")
        ids, off = z["tok_ids"], z["offsets"]
        decode = _decoder(m)
        per_row: dict = {}
        for i, r in enumerate(recs):
            if int(r["k"]) >= fv.K_EVAL:
                continue
            g = ids[off[i]:off[i + 1]][: fv4.CAP_EVAL].tolist()
            per_row.setdefault(int(r["row_idx"]), []).append(fv4.t5_rate(decode, g))
        for row, rates in per_row.items():
            t5[row] = fv4.case_t5(rates)
        print(f"train {m}: {len(per_row)} rows")
    df["t5"] = [t5.get(int(r)) for r in df["row_idx"]]
    out = WORK / "features" / "train_e4.csv"
    df.to_csv(out, index=False, lineterminator="\n")
    return df


def heldout() -> pd.DataFrame:
    rows = []
    for m in MODELS:
        d = WORK / "features" / "cc_v1" / "heldout" / sid(m)
        files = sorted(d.rglob("chunk_*.jsonl.gz"))
        if not files:
            continue
        decode = _decoder(m)
        by_case: dict = {}
        for f in files:
            with gzip.open(f, "rt", encoding="utf-8") as fh:
                for s in [json.loads(x) for x in fh if x.strip()][1:]:
                    by_case.setdefault(s["cc_id"], []).append(s)
        for cid, ss in sorted(by_case.items()):
            ss = sorted(ss, key=lambda s: s["k"])
            feats = fv.case_features([s["prims4096"] for s in ss])
            rows.append({"problem_id": cid, "model_id": m, "agree": feats["agree"], "wait": feats["wait"],
                         "ansminp": feats["ansminp"], "tailconf": feats["tailconf"],
                         "t5": fv4.case_t5([fv4.t5_rate(decode, s["tok_ids"]) for s in ss]),
                         "n_samples": len(ss), "n_finished_within_cap": feats["n_finished_within_cap"],
                         "acc4096_gold": sum(bool(s["correct_at"]["4096"]) for s in ss) / len(ss)})
        print(f"heldout {m}: {len(by_case)} problems")
    df = pd.DataFrame(rows)
    df.to_csv(WORK / "features" / "heldout_e4.csv", index=False, lineterminator="\n")
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["train", "heldout"])
    a = ap.parse_args()
    if a.only in (None, "train"):
        d = train()
        print(d.groupby("model_id")["t5"].describe().round(3).to_string())
    if a.only in (None, "heldout"):
        d = heldout()
        if len(d):
            print(d.groupby("model_id")[["t5", "wait", "ansminp"]].mean().round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
