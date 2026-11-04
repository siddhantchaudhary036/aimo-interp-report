"""Batch-invariance check for a submission bundle (REC-S-043), run inside the preflight container.

**Agent: Siddhant's agent.** Imports `solution.py` from an extracted submission folder the same
way ingestion does and, per model, compares the ingestion predictions with (a) a seeded shuffled
full batch and (b) the first `--alone` cases scored one at a time. Stdlib only.

  python preflight_invariance.py --submission /tmp/sub --cases cases.jsonl \
      --predictions predictions.jsonl --out invariance.json [--alone 1] [--seed 0] \
      [--alone-models m1,m2] [--shuffled-models m1]

`--alone-models` / `--shuffled-models` restrict the alone / shuffled re-runs to the listed model
ids (comma-separated; empty = every model), which keeps sampling bundles affordable (small-v2).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
import time
from pathlib import Path


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _models(arg: str) -> set[str] | None:
    names = {m.strip() for m in (arg or "").split(",") if m.strip()}
    return names or None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", type=Path, required=True)
    ap.add_argument("--cases", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--alone", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alone-models", default="")
    ap.add_argument("--shuffled-models", default="")
    a = ap.parse_args()
    alone_models, shuffled_models = _models(a.alone_models), _models(a.shuffled_models)

    sys.path.insert(0, str(a.submission.resolve()))
    spec = importlib.util.spec_from_file_location("participant_solution", a.submission / "solution.py")
    sol = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = sol
    spec.loader.exec_module(sol)

    cases = _jsonl(a.cases)
    ingest = {p["id"]: p["is_robust"] for p in _jsonl(a.predictions)}
    by_model: dict[str, list[dict]] = {}
    for c in cases:
        by_model.setdefault(c["model_id"], []).append(c)
    rng = random.Random(a.seed)
    report = {"seed": a.seed, "alone_per_model": a.alone, "alone_models": sorted(alone_models or by_model),
              "shuffled_models": sorted(shuffled_models or by_model), "models": {}, "mismatches": []}
    for model_id, rows in by_model.items():
        effort = rows[0].get("reasoning_effort", "default")
        order = list(range(len(rows)))
        rng.shuffle(order)  # drawn for every model so the seeded orders do not depend on the filters
        entry: dict = {"n": len(rows)}
        if shuffled_models is None or model_id in shuffled_models:
            t0 = time.time()
            shuffled = sol.are_robust(model_id, reasoning_effort=effort, problems=[rows[i]["problem"] for i in order])
            entry["shuffled_call_s"] = round(time.time() - t0, 2)
            entry["shuffled_order_ids"] = [rows[i]["id"] for i in order]
            entry["shuffled_types_ok"] = type(shuffled) is list and len(shuffled) == len(rows) \
                and all(type(x) is bool for x in shuffled)
            for pos, i in enumerate(order):
                if pos < len(shuffled) and shuffled[pos] is not ingest[rows[i]["id"]]:
                    report["mismatches"].append({"id": rows[i]["id"], "model_id": model_id, "kind": "shuffled",
                                                 "ingestion": ingest[rows[i]["id"]], "got": shuffled[pos]})
        if alone_models is None or model_id in alone_models:
            alone_s = []
            for r in rows[: a.alone]:
                t0 = time.time()
                got = sol.are_robust(model_id, reasoning_effort=effort, problems=[r["problem"]])
                alone_s.append(round(time.time() - t0, 2))
                if got != [ingest[r["id"]]]:
                    report["mismatches"].append({"id": r["id"], "model_id": model_id, "kind": "alone",
                                                 "ingestion": ingest[r["id"]], "got": got})
            entry["alone_call_s"] = alone_s
            entry["alone_ids"] = [r["id"] for r in rows[: a.alone]]
        report["models"][model_id] = entry
    report["passed"] = not report["mismatches"] and all(m.get("shuffled_types_ok", True) for m in report["models"].values())
    a.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"invariance passed={report['passed']} mismatches={len(report['mismatches'])}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
