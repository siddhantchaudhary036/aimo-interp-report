#!/usr/bin/env python3
"""Summarize cc-v1 samples (smoke or full) for sizing and the Phase 4 screen. **Agent: Siddhant's agent**. CPU, $0.

Reads every chunk under SIDDHANT_WORK/features/cc_v1/<phase>/ (after
`modal volume get --force aimo-features /cc_v1 SIDDHANT_WORK/features/`) and prints, per model:
samples, tokens per sample (mean / p50 / p90), truncation at 16k, gold accuracy at 1k / 2k / 4k / 16k, and
the per-problem pass-rate distribution. Across models: problems where the 4 models' pass rates differ
("mixed", the Phase 4 screen) and a cost projection for the remaining problems from measured tokens.

  .venv\\Scripts\\python.exe SIDDHANT_WORK/tools/cc_report.py --phase smoke [--n-full 218]
Writes SIDDHANT_WORK/features/cc_v1/<phase>_report.json.
"""
from __future__ import annotations

import argparse
import gzip
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
ROOT = WORK / "features" / "cc_v1"
CAPS = ("1024", "2048", "4096", "16384")
# measured vLLM rates on A100-80GB at K x 32-problem chunks will replace these once a full chunk exists
DOLLARS_PER_A100_MIN = 2.10 / 45.0


def load(phase: str) -> dict:
    by_model = defaultdict(list)
    timings = {}
    for f in sorted((ROOT / phase).rglob("chunk_*.jsonl.gz")):
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            lines = [json.loads(l) for l in fh if l.strip()]
        for s in lines[1:]:
            by_model[s["model_id"]].append(s)
    for f in sorted((ROOT / phase).rglob("timing.json")):
        t = json.loads(f.read_text(encoding="utf-8"))
        timings.setdefault(t["model_id"], []).append(t)
    return by_model, timings


def q(vals, p):
    vals = sorted(vals)
    return vals[min(len(vals) - 1, int(p * (len(vals) - 1) + 0.5))] if vals else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="smoke")
    ap.add_argument("--n-full", type=int, default=218)
    args = ap.parse_args()
    by_model, timings = load(args.phase)
    rep = {"phase": args.phase, "models": {}, "projection": {}}
    passrate = defaultdict(dict)
    for m, ss in sorted(by_model.items()):
        toks = [s["n_tokens"] for s in ss]
        per_prob = defaultdict(list)
        for s in ss:
            per_prob[s["cc_id"]].append(s["correct"])
        for cid, v in per_prob.items():
            passrate[cid][m] = sum(v) / len(v)
        t = timings.get(m, [])
        gen_s = sum(x.get("gen_s", 0) for x in t)
        tot_s = sum(x.get("total_s", 0) for x in t)
        new_tok = sum(x.get("new_tokens", 0) for x in t)
        rep["models"][m] = {
            "n_samples": len(ss), "n_problems": len(per_prob),
            "tokens_mean": round(st.mean(toks), 1), "tokens_p50": q(toks, 0.5), "tokens_p90": q(toks, 0.9),
            "trunc_frac_16k": round(sum(not s["finished"] for s in ss) / len(ss), 3),
            "acc_at": {c: round(sum(s["correct_at"][c] for s in ss) / len(ss), 3) for c in CAPS},
            "none_frac_16k": round(sum(s["answer_final"] is None for s in ss) / len(ss), 3),
            "pass_rate_hist": dict(sorted(((f"{k:.2f}", sum(1 for v in per_prob.values() if abs(sum(v) / len(v) - k) < 1e-9))
                                           for k in (0, 0.25, 0.5, 0.75, 1.0)))),
            "gen_s": round(gen_s, 1), "total_s": round(tot_s, 1),
            "tok_s": round(new_tok / gen_s, 1) if gen_s else None,
        }
        # projection: tokens for the remaining problems at this model's measured tokens/sample and tok/s
        if gen_s and new_tok:
            per_problem_s = gen_s / max(1, len(per_prob))
            minutes = per_problem_s * args.n_full / 60.0
            rep["projection"][m] = {"gen_minutes_one_container": round(minutes, 1),
                                    "dollars_gen": round(minutes * DOLLARS_PER_A100_MIN, 2)}
    models = sorted(by_model)
    mixed = []
    for cid, d in sorted(passrate.items()):
        if len(d) < 2:
            continue
        vals = list(d.values())
        mid = [m for m, v in d.items() if 0.25 <= v <= 0.75]
        if max(vals) - min(vals) >= 0.5 or len(mid) >= 2:
            mixed.append({"cc_id": cid, **{m.split("/")[1][:10]: v for m, v in d.items()}})
    rep["mixed_problems"] = mixed
    rep["n_problems_all_models"] = sum(1 for d in passrate.values() if len(d) == len(models))
    if rep["projection"]:
        rep["projection"]["total_dollars_gen"] = round(sum(v["dollars_gen"] for k, v in rep["projection"].items()
                                                           if isinstance(v, dict)), 2)
    out = ROOT / f"{args.phase}_report.json"
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
