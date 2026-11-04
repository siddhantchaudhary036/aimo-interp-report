#!/usr/bin/env python3
"""Lab-v1 labels + E1 features + arm scores (prereg-sub2 §2.5-2.6, §3). **Agent: Siddhant's agent**.

CPU, $0. Pulls nothing itself: reads the chunks pulled with
  modal volume get --force aimo-features /lab_v1 SIDDHANT_WORK/features/
i.e. `SIDDHANT_WORK/features/lab_v1/<sid>/<wave>/chunk_*.jsonl.gz` (+ `lab_v1/prefill/<sid>.json`),
and writes
  SIDDHANT_WORK/features/lab_v1.csv           one row per (model, lab_id) with all 34 samples
  SIDDHANT_WORK/data/lab-v1/label_summary.json counts per model, mixed-label problem rate, pairs
Label rule (§2.5): n_c = correct label samples of 10 per condition; unsolved iff n_orig < 7;
d = max(n_orig - n_D, n_orig - n_R); robust iff d <= 1, non-robust iff d >= 3, null iff d == 2.
Arm scores use the frozen normalizers / tau in `experiments/PREREG-SUB2/constants.json`.

Run from the repo root:
  .venv\\Scripts\\python.exe SIDDHANT_WORK/tools/build_lab_features.py [--dir SIDDHANT_WORK/features/lab_v1]
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "v2"))
import features_v2 as fv  # noqa: E402

SMALL = ("Qwen/Qwen3.5-4B", "Skywork/Skywork-OR1-Math-7B", "allenai/Olmo-3-7B-Think",
         "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B")
K_LABEL, K_FEAT, SOLVE_MIN = 10, 4, 7


def safe_id(m: str) -> str:
    return m.replace("/", "__")


def label_from_counts(n_orig: int, n_d: int, n_r: int) -> tuple[str, float]:
    """(label, max_drop) by prereg-sub2 §2.5 (10 samples per condition)."""
    md = max(n_orig - n_d, n_orig - n_r) / K_LABEL
    if n_orig < SOLVE_MIN:
        return "unsolved", md
    d = max(n_orig - n_d, n_orig - n_r)
    if d <= 1:
        return "robust", md
    if d >= 3:
        return "non-robust", md
    return "null", md


def mixed_summary(df: pd.DataFrame) -> dict:
    """Mixed-label problem rate (§2.6) and within-problem (robust, non-robust) pair count."""
    lab = df[df["label"].isin(["robust", "non-robust"])]
    per = lab.groupby("lab_id")["label"].agg(lambda s: Counter(s))
    multi = [p for p, c in per.items() if sum(c.values()) >= 2]
    mixed = [p for p, c in per.items() if c.get("robust", 0) >= 1 and c.get("non-robust", 0) >= 1]
    pairs = int(sum(c.get("robust", 0) * c.get("non-robust", 0) for c in per.values))
    return {"n_problems_ge2_labelled": len(multi), "n_mixed_problems": len(mixed),
            "mixed_label_problem_rate": (len(mixed) / len(multi)) if multi else None,
            "mixed_problems": sorted(mixed), "n_pairs": pairs,
            "informative": bool((lab["label"] == "robust").sum() >= 3 and (lab["label"] == "non-robust").sum() >= 3),
            "underpowered": pairs < 8}


def load_samples(root: Path) -> dict:
    """{(model_id, lab_id): [samples]} over every wave folder."""
    out: dict = {}
    for m in SMALL:
        for path in sorted((root / safe_id(m)).glob("*/chunk_*.jsonl.gz")):
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                lines = [json.loads(l) for l in fh if l.strip()]
            for s in lines[1:]:
                out.setdefault((m, s["lab_id"]), []).append(s)
    return out


def b1_centred(root: Path, norms: dict) -> dict:
    """{(model, lab_id): centred z(min20)} if all 4 models' prefill exists, else {}."""
    z = {}
    for m in SMALL:
        p = root / "prefill" / f"{safe_id(m)}.json"
        if not p.exists():
            return {}
        rec = json.loads(p.read_text(encoding="utf-8"))
        st = norms["b1_min20"][m]
        z[m] = {k: fv.zscore(v, st["mean"], st["std"]) for k, v in rec["min20"].items()}
    out = {}
    for lid in set.intersection(*(set(v) for v in z.values())):
        mean = sum(z[m][lid] for m in SMALL) / len(SMALL)
        for m in SMALL:
            out[(m, lid)] = z[m][lid] - mean
    return out


def build(root: Path, consts: dict, problems: dict) -> tuple[pd.DataFrame, dict]:
    samples = load_samples(root)
    norms = consts["normalizers"]
    b1 = b1_centred(root, norms)
    rows, missing = [], []
    for (m, lid), ss in sorted(samples.items()):
        lab = {c: sorted([s for s in ss if s["kind"] == "label" and s["cond"] == c], key=lambda s: s["k"])
               for c in ("orig", "D", "R")}
        feat = sorted([s for s in ss if s["kind"] == "feature"], key=lambda s: s["k"])
        if any(len(v) != K_LABEL for v in lab.values()) or len(feat) != K_FEAT:
            missing.append((m, lid))
            continue
        n = {c: sum(bool(s["correct"]) for s in v) for c, v in lab.items()}
        label, md = label_from_counts(n["orig"], n["D"], n["R"])
        f = fv.case_features([s["prims"] for s in feat])
        z = fv.z_feats(f, norms["trace"][m])
        row = {"model_id": m, "reasoning_effort": "default", "lab_id": lid, "problem": problems[lid]["original"],
               "level": problems[lid]["level"], "gold": problems[lid]["gold"],
               "n_orig": n["orig"], "n_D": n["D"], "n_R": n["R"], "acc_orig": n["orig"] / K_LABEL,
               "acc_D": n["D"] / K_LABEL, "acc_R": n["R"] / K_LABEL, "max_drop": md, "label": label,
               "is_robust": {"robust": True, "non-robust": False}.get(label),
               **{f"n_trunc_{c}": sum(bool(s["truncated"]) for s in v) for c, v in lab.items()},
               **{f"n_none_{c}": sum(s["answer_final"] is None for s in v) for c, v in lab.items()},
               **{f"tokens_mean_{c}": sum(s["n_tokens"] for s in v) / K_LABEL for c, v in lab.items()},
               "feat_tokens_mean": sum(s["n_tokens"] for s in feat) / K_FEAT,
               "feat_n_forced": K_FEAT - f["n_finished_within_cap"],
               "agree": f["agree"], "modal": str(f["modal"]), "wait": f["wait"], "ansminp": f["ansminp"],
               "tailconf": f["tailconf"], "z_wait": z["wait"], "z_ansminp": z["ansminp"], "z_tailconf": z["tailconf"],
               "b1_centred": b1.get((m, lid), math.nan)}
        for arm in fv.ARMS:
            s = fv.arm_score(arm, f, z, row["b1_centred"])
            row[f"score_{arm}"] = s
            row[f"pred_{arm}"] = fv.predict(s, consts["tau"][arm]) if math.isfinite(s) else None
        row["score_C4"] = f["agree"]
        rows.append(row)
    df = pd.DataFrame(rows)
    summ = {"n_rows": len(df), "missing_rows": [list(x) for x in missing],
            "b1_evaluated": bool(b1), "per_model": {}}
    for m in SMALL:
        d = df[df["model_id"] == m] if len(df) else df
        summ["per_model"][m] = {k: int((d["label"] == k).sum()) if len(d) else 0
                                for k in ("robust", "non-robust", "null", "unsolved")} | {
            "rows": int(len(d)), "solved": int((d["label"] != "unsolved").sum()) if len(d) else 0}
    if len(df):
        summ.update(mixed_summary(df))
        lab_cols = [f"n_trunc_{c}" for c in ("orig", "D", "R")]
        summ["label_trunc_rate"] = float(df[lab_cols].to_numpy().sum() / (len(df) * 3 * K_LABEL))
        summ["label_trunc_rate_per_model"] = {m: float(df.loc[df.model_id == m, lab_cols].to_numpy().sum()
                                                       / max(1, (df.model_id == m).sum() * 3 * K_LABEL)) for m in SMALL}
        summ["label_counts"] = {k: int((df["label"] == k).sum()) for k in ("robust", "non-robust", "null", "unsolved")}
    return df, summ


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(WORK / "features" / "lab_v1"))
    ap.add_argument("--constants", default=str(WORK / "experiments" / "PREREG-SUB2" / "constants.json"))
    ap.add_argument("--problems", default=str(WORK / "data" / "lab-v1" / "problems.jsonl"))
    ap.add_argument("--out", default=str(WORK / "features" / "lab_v1.csv"))
    ap.add_argument("--summary", default=str(WORK / "data" / "lab-v1" / "label_summary.json"))
    a = ap.parse_args()
    consts = json.loads(Path(a.constants).read_text(encoding="utf-8"))
    problems = {p["lab_id"]: p for p in (json.loads(l) for l in Path(a.problems).read_text(encoding="utf-8").splitlines() if l.strip())}
    df, summ = build(Path(a.dir), consts, problems)
    df.to_csv(a.out, index=False, lineterminator="\n")
    Path(a.summary).write_text(json.dumps(summ, indent=2), encoding="utf-8", newline="\n")
    print(f"wrote {a.out} ({len(df)} rows) and {a.summary}")
    print(json.dumps({k: v for k, v in summ.items() if k != "per_model"}, indent=1))
    for m, v in summ["per_model"].items():
        print(f"  {m}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
