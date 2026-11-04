#!/usr/bin/env python3
"""E1 features for the 37 small train rows + label-free normalizers (prereg-sub2 §3.2-3.4; plan item 3).

**Agent: Siddhant's agent** (workflow wf_bcbbc4157bedbf64). CPU, $0, label-free: this script never
reads `is_robust` or `max_drop` (asserted: the columns are dropped on load).

Source: RUN-S-012 vLLM traces `SIDDHANT_WORK/features/oracle_v1/<sid>/{samples.jsonl.gz,traces.npz}`,
samples k = 0..3 of each row, truncated at CAP_EVAL = 4096 (answers["4096"], forced_logconf["4096"],
n_wait["4096"]; tail window and answer span from tok_ids / lps via features_v2). Tokenizers come from
the local HF cache (`runtime.load_tokenizer`, offline) for `</think>` ids and decoding.

Run from the repo root:
  .venv\\Scripts\\python.exe SIDDHANT_WORK/tools/build_train_e1_features.py
Writes SIDDHANT_WORK/features/train_e1.csv and SIDDHANT_WORK/experiments/PREREG-SUB2/normalizers.json.
"""
from __future__ import annotations

import gzip
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "v1"))
sys.path.insert(0, str(WORK / "v2"))
import features_v2 as fv  # noqa: E402

SMALL_MODELS = ("Qwen/Qwen3.5-4B", "Skywork/Skywork-OR1-Math-7B", "allenai/Olmo-3-7B-Think",
                "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B")
MIN_ROWS_OWN_STD = 8
LABEL_COLS = ("is_robust", "max_drop")
CAP = str(fv.CAP_EVAL)


def safe_id(m: str) -> str:
    return m.replace("/", "__")


def compute_normalizers(df: pd.DataFrame, use: np.ndarray | None = None) -> dict:
    """§3.4 trace normalizers from the rows where `use` is True (default all): per model mean and
    population std over finite values; a model with < 8 finite rows keeps its own mean and uses the
    pooled within-model std over the 4 models."""
    use = np.ones(len(df), dtype=bool) if use is None else np.asarray(use, dtype=bool)
    out = {m: {} for m in SMALL_MODELS}
    for f in fv.TRACE_FEATURES:
        ss, nn, per = 0.0, 0, {}
        for m in SMALL_MODELS:
            x = df.loc[use & (df["model_id"] == m).to_numpy(), f].to_numpy(dtype=float)
            x = x[np.isfinite(x)]
            mu = float(x.mean()) if len(x) else float("nan")
            per[m] = (mu, float(x.std(ddof=0)) if len(x) else float("nan"), len(x))
            if len(x):
                ss += float(((x - mu) ** 2).sum())
                nn += len(x)
        pooled = math.sqrt(ss / nn) if nn else float("nan")
        for m, (mu, sd, n) in per.items():
            own = n >= MIN_ROWS_OWN_STD
            out[m][f] = {"mean": mu, "std": sd if own else pooled, "n": n,
                         "std_rule": "own" if own else "pooled_within_model"}
    return out


def b1_ref_normalizers() -> dict:
    out = {}
    for m in SMALL_MODELS:
        z = np.load(WORK / "features" / "prefill_v1" / f"{safe_id(m)}.npz", allow_pickle=True)
        ref = z["kind"].astype(str) == "ref"
        v = z["min20"].astype(float)[ref]
        out[m] = {"mean": float(v.mean()), "std": float(v.std(ddof=0)), "n": int(ref.sum()),
                  "source": "RUN-S-011 prefill_v1 ref100 (kind=ref)"}
    return out


def model_features(rt, m: str, rows: dict[int, dict]) -> list[dict]:
    tok, _ = rt.load_tokenizer(m)
    decode = lambda ids: tok.decode(list(ids), skip_special_tokens=False)  # noqa: E731
    close_ids = rt.encode_prompt(tok, rt.THINK_CLOSE)
    mdir = WORK / "features" / "oracle_v1" / safe_id(m)
    recs = [json.loads(l) for l in gzip.open(mdir / "samples.jsonl.gz", "rt", encoding="utf-8") if l.strip()]
    tr = np.load(mdir / "traces.npz")
    by_row: dict[int, list] = {}
    diffs = []
    for i, rec in enumerate(recs):
        if rec["k"] >= fv.K_EVAL:
            continue
        o0, o1 = int(tr["offsets"][i]), int(tr["offsets"][i + 1])
        assert int(tr["row_idx"][i]) == rec["row_idx"] and int(tr["k"][i]) == rec["k"], "trace order mismatch"
        ids = tr["tok_ids"][o0:o1].tolist()
        lps = tr["lps"][o0:o1].astype(np.float64).tolist()
        assert len(ids) == rec["n_tokens"]
        p = fv.sample_primitives(ids, lps, rec["finished"], rec["answers"][CAP], decode, close_ids,
                                 forced_logconf=rec.get("forced_logconf", {}).get(CAP),
                                 wait_count=rec["n_wait"][CAP])
        if p["finished_within_cap"] and rec.get("ans_minp") is not None and math.isfinite(p["ans_conf"]):
            diffs.append(abs(p["ans_conf"] - rec["ans_minp"]))
        by_row.setdefault(rec["row_idx"], []).append((rec["k"], p))
    out = []
    for row_idx, ps in sorted(by_row.items()):
        ps.sort(key=lambda kp: kp[0])
        assert [k for k, _ in ps] == list(range(fv.K_EVAL)), f"{m} row {row_idx}: samples {[k for k, _ in ps]}"
        prims = [p for _, p in ps]
        f = fv.case_features(prims)
        r = rows[row_idx]
        out.append({"row_idx": row_idx, "model_id": m, "problem_hash": r["problem_hash"], "family_id": r["family_id"],
                    "agree": f["agree"], "modal": str(f["modal"]), "wait": f["wait"], "ansminp": f["ansminp"],
                    "tailconf": f["tailconf"], "n_finished_within_cap": f["n_finished_within_cap"],
                    "n_forced": fv.K_EVAL - f["n_finished_within_cap"],
                    "n_none": sum(p["answer_at_cap"] is None for p in prims),
                    "mean_n_gen": float(np.mean([p["n_gen"] for p in prims]))})
    print(f"{m}: {len(out)} rows; ans_conf vs stored ans_minp max |diff| "
          f"{max(diffs) if diffs else float('nan'):.4g} over {len(diffs)} finished samples")
    return out


def main() -> int:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import runtime as rt  # noqa: PLC0415

    src = WORK / "data" / "train-main-v2" / "rows_small.jsonl"
    raw = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = {}
    for i, r in enumerate(raw):
        rows[i] = {k: v for k, v in r.items() if k not in LABEL_COLS}  # label-free by construction
        assert not set(LABEL_COLS) & set(rows[i])
    feats = []
    for m in SMALL_MODELS:
        feats += model_features(rt, m, {i: r for i, r in rows.items() if r["model_id"] == m})
    df = pd.DataFrame(feats).sort_values("row_idx").reset_index(drop=True)
    assert len(df) == 37 and not set(LABEL_COLS) & set(df.columns)
    assert df["agree"].notna().all()
    out = WORK / "features" / "train_e1.csv"
    df.to_csv(out, index=False, lineterminator="\n")
    norms = {"schema": "prereg-sub2 §3.4", "trace": compute_normalizers(df), "b1_min20": b1_ref_normalizers(),
             "source": "SIDDHANT_WORK/features/train_e1.csv (37 small train rows at E1, label-free)",
             "k_eval": fv.K_EVAL, "cap_eval": fv.CAP_EVAL}
    ndir = WORK / "experiments" / "PREREG-SUB2"
    ndir.mkdir(parents=True, exist_ok=True)
    (ndir / "normalizers.json").write_text(json.dumps(norms, indent=2), encoding="utf-8", newline="\n")
    print(f"wrote {out} ({len(df)} rows) and {ndir / 'normalizers.json'}")
    print(df.groupby("model_id")[["agree", "wait", "ansminp", "tailconf", "n_forced", "n_none", "mean_n_gen"]]
          .mean().round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
