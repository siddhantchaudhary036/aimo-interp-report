#!/usr/bin/env python3
"""Step C oracle features (REC-S-023 / REC-S-011). **Agent: Siddhant's agent**.

Reads the RUN-S-012 outputs pulled with
  modal volume get aimo-features /oracle_v1 SIDDHANT_WORK/features/
(`SIDDHANT_WORK/features/oracle_v1/<safe_id>/{samples.jsonl.gz,traces.npz,timing.json}`) and writes
`SIDDHANT_WORK/features/oracle_k8.csv`: one row per small train row (37), with the floor columns
(problem, family_text, family_id, model_id, reasoning_effort, is_robust, max_drop) plus

  f_agree2k / 4k / 8k / 16k / full   R1 agreement (prereg §2; None never matches), K = 8
  f_agree8k_k6, f_agree8k_k4         same, first 6 / 4 samples (smaller eval K)
  f_agree8k_tie                      C8-tie: f_agree8k + 0.01 * z_model(tailconf at cap 8k)
  x_ansminp, x_deepconf, x_tailconf, x_len, x_wait, x_ucslope
                                     exploratory R2/R5 scalars at cap 8k, z-scored per model over
                                     its train rows (prereg R2/R5); raw values in raw_* columns
  d_*                                diagnostics: None share at 8k/full, finished share, tokens

Approximation (exploratory only): for forced (unfinished-at-8k) samples, `ansminp` uses
exp(sum of forced answer-token log-probs), a lower bound of the min-token probability.
Run from the repo root: .venv\\Scripts\\python.exe SIDDHANT_WORK/tools/build_oracle_features.py
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "v1"))
import runtime as rt  # noqa: E402

CAPS = ("2048", "4096", "8192", "16384", "full")
CAP8 = 8192
FLOOR = ["problem", "family_text", "family_id", "model_id", "reasoning_effort", "is_robust", "max_drop"]


def _nan(x):
    return float("nan") if x is None else float(x)


def agree(answers):
    if not answers or any(a == "__missing__" for a in answers):
        return float("nan")
    return rt.agreement(answers)[1]


def trace_scalars(lps: np.ndarray, n: int, think_end) -> dict:
    """Cap-8k trace scalars from raw sampled-token log-probs."""
    m = min(n, CAP8)
    lp = lps[:m].astype(np.float64)
    lp = lp[np.isfinite(lp)] if m else lp
    end = think_end if think_end is not None and think_end <= m else m
    tail = lps[max(0, end - 512):end].astype(np.float64)
    tail = tail[np.isfinite(tail)]
    out = {"tailconf": float(tail.mean()) if tail.size else float("nan"),
           "len": float(end), "m": m}
    if lp.size:
        g = min(2048, lp.size)
        cs = np.concatenate([[0.0], np.cumsum(lp)])
        groups = (cs[g:] - cs[:-g]) / g
        q = max(1, int(math.ceil(0.10 * groups.size)))
        out["deepconf"] = float(np.sort(groups)[:q].mean())
        p = np.exp(lp)
        u = p * (1 - p)
        t = max(1, u.size // 3)
        out["ucslope"] = float(u[-t:].mean() - u[:t].mean())
    else:
        out["deepconf"] = out["ucslope"] = float("nan")
    return out


def model_rows(mdir: Path) -> dict:
    recs = [json.loads(l) for l in gzip.open(mdir / "samples.jsonl.gz", "rt", encoding="utf-8") if l.strip()]
    tr = np.load(mdir / "traces.npz") if (mdir / "traces.npz").exists() else None
    by_row: dict[int, list] = {}
    for i, rec in enumerate(recs):
        if tr is not None:
            o0, o1 = int(tr["offsets"][i]), int(tr["offsets"][i + 1])
            assert int(tr["row_idx"][i]) == rec["row_idx"] and int(tr["k"][i]) == rec["k"], "trace order mismatch"
            rec["_sc"] = trace_scalars(tr["lps"][o0:o1], rec["n_tokens"], rec.get("think_end"))
        by_row.setdefault(rec["row_idx"], []).append(rec)
    out = {}
    for row, rs in by_row.items():
        rs.sort(key=lambda r: r["k"])
        ans = {c: [r["answers"].get(c, "__missing__") for r in rs] for c in CAPS}
        f = {f"f_agree{c if c == 'full' else str(int(c) // 1024) + 'k'}": agree(ans[c]) for c in CAPS}
        f["f_agree8k_k6"] = agree(ans["8192"][:6])
        f["f_agree8k_k4"] = agree(ans["8192"][:4])
        modal8 = rt.agreement(ans["8192"])[0] if "__missing__" not in ans["8192"] else None
        mod_rs = [r for r in rs if modal8 is not None and r["answers"].get("8192") == modal8]
        raw = {}
        if all("_sc" in r for r in rs):
            raw["tailconf"] = np.nanmean([r["_sc"]["tailconf"] for r in mod_rs]) if mod_rs else float("nan")
            raw["deepconf"] = float(np.nanmean([r["_sc"]["deepconf"] for r in rs]))
            raw["len"] = float(np.mean([r["_sc"]["len"] for r in rs]))
            raw["wait"] = float(np.mean([r["n_wait"]["8192"] / max(1e-9, r["_sc"]["m"] / 1000.0) for r in rs]))
            raw["ucslope"] = float(np.nanmean([r["_sc"]["ucslope"] for r in rs]))
            mins = []
            for r in mod_rs:
                if r["finished"] and r["n_tokens"] <= CAP8:
                    mins.append(_nan(r.get("ans_minp")))
                else:
                    lc = r.get("forced_logconf", {}).get("8192")
                    mins.append(math.exp(lc) if lc is not None else float("nan"))
            raw["ansminp"] = float(np.nanmean(mins)) if mins and not all(math.isnan(x) for x in mins) else float("nan")
        else:  # HF fallback: tail confidence only
            raw["tailconf"] = float(np.nanmean([_nan(r.get("tail_conf")) for r in mod_rs])) if mod_rs else float("nan")
            for k in ("deepconf", "len", "wait", "ucslope", "ansminp"):
                raw[k] = float("nan")
        n_tok = [r["n_tokens"] for r in rs]
        f.update({f"raw_{k}": v for k, v in raw.items()})
        f.update(d_K=len(rs), d_engine=rs[0].get("engine"), d_none8k=sum(a is None for a in ans["8192"]) / len(rs),
                 d_nonefull=sum(a is None for a in ans["full"]) / len(rs),
                 d_finished=sum(bool(r["finished"]) for r in rs) / len(rs),
                 d_tokens_mean=float(np.mean(n_tok)), d_tokens_max=int(max(n_tok)), d_modal8k=str(modal8))
        out[row] = f
    return out


def zscore_by(frame: pd.DataFrame, col: str, by: str) -> pd.Series:
    g = frame.groupby(by)[col]
    sd = g.transform("std").replace(0, np.nan)
    return ((frame[col] - g.transform("mean")) / sd).fillna(0.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(WORK / "features" / "oracle_v1"))
    ap.add_argument("--rows", default=str(WORK / "data" / "train-main-v2" / "rows_small.jsonl"))
    ap.add_argument("--out", default=str(WORK / "features" / "oracle_k8.csv"))
    a = ap.parse_args()
    rows = [json.loads(l) for l in Path(a.rows).read_text(encoding="utf-8").splitlines() if l.strip()]
    feats = {}
    for m in sorted({r["model_id"] for r in rows}):
        mdir = Path(a.dir) / rt.safe_id(m)
        if not (mdir / "samples.jsonl.gz").exists():
            print(f"missing {mdir}; rows of {m} get NaN features")
            continue
        feats.update(model_rows(mdir))
    recs = []
    for i, r in enumerate(rows):
        rec = {k: r.get(k) for k in FLOOR}
        rec.update(problem_hash=r["problem_hash"], row_idx=i, **feats.get(i, {}))
        recs.append(rec)
    df = pd.DataFrame(recs)
    if "raw_tailconf" in df:
        df["f_agree8k_tie"] = df["f_agree8k"] + 0.01 * zscore_by(df, "raw_tailconf", "model_id")
        for k in ("ansminp", "deepconf", "tailconf", "len", "wait", "ucslope"):
            df[f"x_{k}"] = zscore_by(df, f"raw_{k}", "model_id")
    df.to_csv(a.out, index=False)
    cols = [c for c in df.columns if c.startswith(("f_", "d_none", "d_fin", "d_tok"))]
    print(f"wrote {a.out}: {len(df)} rows")
    print(df.groupby("model_id")[cols].mean(numeric_only=True).round(3).T.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
