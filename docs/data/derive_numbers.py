"""Small CPU derivations the extended report quotes that no earlier output file states directly.

    python docs/data/derive_numbers.py        # -> docs/data/derived_numbers.json

Reads only released files (dev_split/, outputs/). Nothing is fitted.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def find(rel: str) -> Path:
    for base in (ROOT, ROOT / "release"):
        for r in (rel, rel.replace("outputs/", "out/")):
            p = base / r
            if p.is_file():
                return p
    raise FileNotFoundError(rel)


def main() -> int:
    dev = pd.read_csv(find("dev_split/dev_ids_labels_scores.csv"))
    rt = pd.read_csv(find("outputs/reader_table.csv"))
    out = {}

    # Never-solved dev cases: base accuracy 0 means no drop is possible, so the rule calls them robust.
    out["dev_cases"] = int(len(dev))
    out["dev_never_solved"] = int(dev.base_zero.sum())
    out["dev_never_solved_labelled_robust"] = int(((dev.base_zero) & (dev.label == "robust")).sum())

    # Problem-only judge Q3: is the score constant within a problem? (case_id is the problem id in this table.)
    q3 = {}
    for c in ("qwen_Q3", "oss_Q3"):
        spread = dev.groupby("case_id")[c].agg(lambda x: float(x.max() - x.min()))
        q3[c] = {"n_problems": int(len(spread)), "n_problems_with_spread": int((spread > 0).sum()),
                 "max_spread": round(float(spread.max()), 4)}
    out["dev_problem_only_judge_spread"] = q3

    # Highest across-case AUROC on dev among all readers.
    d = rt[rt.dataset == "dev"].sort_values("auroc", ascending=False)
    out["dev_auroc_rank"] = [{"reader": r.reader, "auroc": round(float(r.auroc), 3)} for r in d.head(3).itertuples()]

    # How many readers per set have a nominal (uncorrected) within-problem p < 0.05.
    for ds in ("dev", "lab"):
        sub = rt[(rt.dataset == ds) & rt.wpa_p.notna()]
        out[f"{ds}_n_readers_tested"] = int(len(sub))
        out[f"{ds}_n_nominal_p05"] = int((sub.wpa_p < 0.05).sum())

    # Test-retest counts behind the repeat shares (relabel_results.json rows: label = first run, label2 = second).
    rr = json.loads(find("outputs/relabel_results.json").read_text(encoding="utf-8"))["rows"]
    first_ns = [r for r in rr if r["label"] == "spurious"]
    first_r = [r for r in rr if r["label"] == "robust"]
    mixed2 = {pid for pid in {r["problem_id"] for r in rr}
              if {"robust", "spurious"} <= {r["label2"] for r in rr if r["problem_id"] == pid}}
    out["retest"] = {"first_nonrobust": len(first_ns), "nonrobust_repeated": sum(r["label2"] == "spurious" for r in first_ns),
                     "first_robust": len(first_r), "robust_repeated": sum(r["label2"] == "robust" for r in first_r),
                     "problems": len({r["problem_id"] for r in rr}), "problems_still_mixed": len(mixed2)}

    # Compute ledger totals (Modal credit, US dollars).
    led = [json.loads(l) for l in find("compute_ledger.jsonl").open(encoding="utf-8") if l.strip()]
    sid = [r for r in led if str(r.get("run_id", "")).startswith("RUN-S")]
    meg = [r for r in led if r not in sid]
    dollars = lambda rs: round(sum(r.get("actual_dollars") or 0 for r in rs), 2)  # noqa: E731
    out["ledger"] = {"entries": len(led), "total": dollars(led), "siddhant_entries": len(sid),
                     "siddhant": dollars(sid), "meghna_entries": len(meg), "meghna": dollars(meg),
                     "report_gpu_runs": dollars([r for r in led if r.get("run_id") in ("RUN-S-079", "RUN-S-080", "RUN-S-086")])}

    (HERE / "derived_numbers.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
