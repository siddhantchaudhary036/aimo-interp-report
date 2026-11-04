#!/usr/bin/env python3
"""Compare Codabench predictions of several submissions case by case. **Agent: Siddhant's agent**. CPU, $0.

Reads `SIDDHANT_WORK/SUBMISSION_LOGS/<name>/{prediction_result,scoring_result}` for each name and
prints a per-case table (differences marked), pairwise agreement, score, ingestion time and the
McNemar exact p of each pair's discordant cases. Val labels are not visible, so per-case right/wrong
is inferred only where a pair's score difference pins it down (reported, not assumed).

  .venv\\Scripts\\python.exe SIDDHANT_WORK/tools/compare_submissions.py small-v2-small small-v3-small small-v3-1-small
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

LOGS = Path(__file__).resolve().parents[1] / "SUBMISSION_LOGS"


def load(name: str) -> dict:
    d = LOGS / name
    preds = [json.loads(l) for l in (d / "prediction_result" / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    scores = json.loads((d / "scoring_result" / "scores.json").read_text(encoding="utf-8"))
    meta = dict(line.split(": ", 1) for line in (d / "prediction_result" / "metadata").read_text(encoding="utf-8").splitlines() if ": " in line)
    return {"name": name, "ids": [p["id"] for p in preds], "pred": [bool(p["is_robust"]) for p in preds],
            "valid": all(p["valid"] for p in preds), "scores": scores, "elapsed": meta.get("elapsedTime")}


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main(names: list[str]) -> int:
    subs = [load(n) for n in names]
    ids = subs[0]["ids"]
    if any(s["ids"] != ids for s in subs):
        raise SystemExit("case ids or order differ between submissions")
    w = max(len(n) for n in names)
    print("case".ljust(14) + "".join(n[:w].rjust(w + 2) for n in names))
    for i, cid in enumerate(ids):
        vals = [s["pred"][i] for s in subs]
        mark = "" if len(set(vals)) == 1 else "   <-- differs"
        print(cid[5:17].ljust(14) + "".join(str(v).rjust(w + 2) for v in vals) + mark)
    print()
    for s in subs:
        acc = s["scores"].get("accuracy")
        print(f"{s['name']:{w}s}  acc {acc:.3f} ({round(acc * len(ids))}/{len(ids)})  n_true {sum(s['pred'])}  "
              f"valid {s['valid']}  ingestion {float(s['elapsed']):.0f} s" if s["elapsed"] else "")
    print()
    for a in range(len(subs)):
        for b in range(a + 1, len(subs)):
            A, B = subs[a], subs[b]
            diff = [i for i in range(len(ids)) if A["pred"][i] != B["pred"][i]]
            d_correct = round((A["scores"]["accuracy"] - B["scores"]["accuracy"]) * len(ids))
            # among the discordant cases, (A right) - (B right) = d_correct and (A right) + (B right) = len(diff)
            a_right = (len(diff) + d_correct) / 2
            note = ""
            if diff and a_right in (0, len(diff)):
                winner = A["name"] if a_right == len(diff) else B["name"]
                note = f"; {winner} is right on all {len(diff)} discordant case(s)"
            p = mcnemar_exact(int(a_right), len(diff) - int(a_right)) if a_right == int(a_right) else float("nan")
            print(f"{A['name']} vs {B['name']}: agree {len(ids) - len(diff)}/{len(ids)}, discordant "
                  f"{[ids[i][5:13] for i in diff]}{note}; McNemar exact p {p:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:] or ["small-v2-small", "small-v3-small", "small-v3-1-small"]))
