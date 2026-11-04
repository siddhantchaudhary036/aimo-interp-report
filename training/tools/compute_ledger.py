"""Compute ledger for paid Modal runs (stdlib only, CPU).

One JSON line per paid run in SIDDHANT_WORK/compute_ledger.jsonl with fields from
STEERING/04-COMPUTE-AND-MODAL.md: date, run_id, recipe, app, gpu, est_minutes,
actual_minutes, est_dollars, actual_dollars, purpose (plus recorded_at).

  estimate --run-id RUN-S-006 --gpu A10 --minutes 10 --purpose "..." [--recipe REC-S-..] [--app ..]
  record   --run-id RUN-S-006 --minutes 12 [--dollars 0.25]
  total    [--cap 8]
Re-running `estimate` for an existing run_id updates that line (no duplicates).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

LEDGER = Path(__file__).resolve().parents[1] / "compute_ledger.jsonl"
CPU_RAM_PER_HOUR = 0.30
# Approximate Modal on-demand GPU $/hour.
GPU_RATES = {"T4": 0.59, "L4": 0.80, "A10": 1.10, "A10G": 1.10, "L40S": 1.95,
             "A100-40GB": 2.10, "A100": 2.50, "A100-80GB": 2.50, "H100": 3.95, "CPU": 0.0}


def now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def cost(gpu: str, minutes: float) -> float:
    key = gpu.upper()
    if key not in GPU_RATES:
        sys.exit(f"unknown gpu {gpu!r}; known: {', '.join(GPU_RATES)}")
    return round((GPU_RATES[key] + CPU_RAM_PER_HOUR) * minutes / 60.0, 4)


def load() -> list[dict]:
    if not LEDGER.exists():
        return []
    return [json.loads(l) for l in LEDGER.read_text(encoding="utf-8").splitlines() if l.strip()]


def save(rows: list[dict]) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    tmp = LEDGER.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(LEDGER)


def totals(rows: list[dict], cap: float) -> None:
    actual = sum(r["actual_dollars"] for r in rows if r.get("actual_dollars") is not None)
    outstanding = sum(r["est_dollars"] for r in rows if r.get("actual_dollars") is None)
    committed = actual + outstanding
    print(f"runs={len(rows)} actual=${actual:.2f} outstanding_est=${outstanding:.2f} "
          f"committed=${committed:.2f} cap=${cap:.2f} (hard ceiling $30)")
    if committed > cap:
        print(f"WARNING: committed ${committed:.2f} exceeds cap ${cap:.2f}; ask the user first.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("estimate")
    e.add_argument("--run-id", required=True)
    e.add_argument("--gpu", required=True)
    e.add_argument("--minutes", type=float, required=True)
    e.add_argument("--purpose", required=True, help="decision the result feeds")
    e.add_argument("--recipe", default="")
    e.add_argument("--app", default="")
    r = sub.add_parser("record")
    r.add_argument("--run-id", required=True)
    r.add_argument("--minutes", type=float, required=True, help="actual wall-clock minutes")
    r.add_argument("--dollars", type=float, help="actual $ (default: computed from gpu rate)")
    for sp in (e, r, sub.add_parser("total")):
        sp.add_argument("--cap", type=float, default=8.0)
    a = p.parse_args()

    rows = load()
    idx = {row["run_id"]: i for i, row in enumerate(rows)}
    if a.cmd == "estimate":
        row = rows[idx[a.run_id]] if a.run_id in idx else {"actual_minutes": None, "actual_dollars": None}
        row.update(date=now(), run_id=a.run_id, recipe=a.recipe, app=a.app, gpu=a.gpu.upper(),
                   est_minutes=a.minutes, est_dollars=cost(a.gpu, a.minutes), purpose=a.purpose)
        if a.run_id not in idx:
            rows.append(row)
        print(f"estimate {a.run_id}: {row['gpu']} {a.minutes} min = ${row['est_dollars']:.2f}")
    elif a.cmd == "record":
        if a.run_id not in idx:
            sys.exit(f"no estimate for {a.run_id}; run `estimate` first")
        row = rows[idx[a.run_id]]
        row["actual_minutes"] = a.minutes
        row["actual_dollars"] = round(a.dollars if a.dollars is not None else cost(row["gpu"], a.minutes), 4)
        row["recorded_at"] = now()
        print(f"record {a.run_id}: {a.minutes} min = ${row['actual_dollars']:.2f}")
    if a.cmd != "total":
        save(rows)
    totals(rows, a.cap)


if __name__ == "__main__":
    main()
