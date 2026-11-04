#!/usr/bin/env python3
"""Problem texts of Meghna's frozen held-out clean lab, for the v4 confirmation run. **Agent: Siddhant's agent**.

CPU, label-free (reads problem ids and texts, never labels). Matches `frozen_problems.csv` problem_id
(= sha256(text)[:16]) against the cc-v1 pool and, for the rest, MathArena 2025/2026 contest datasets.
Meghna's rule (corrections log 2026-10-12): this list is used once, for confirmation; never to fit
anything that ships.

  .venv\\Scripts\\python.exe SIDDHANT_WORK/tools/build_heldout_meghna.py
Writes SIDDHANT_WORK/data/heldout-meghna/problems.jsonl (cc_id = problem_id, gold, problem, source).
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
ROOT = WORK.parent
sys.path.insert(0, str(WORK / "tools"))
import build_cc_pool as bcp  # noqa: E402
import build_external_ref as ber  # noqa: E402

FROZEN = ROOT / "MEGHNA_WORK" / "experiments" / "03-label-lab" / "frozen_problems.csv"
UNSCREENED = ROOT / "MEGHNA_WORK" / "experiments" / "03-label-lab" / "unscreened_clean_pool.csv"
OUT = WORK / "data" / "heldout-meghna" / "problems.jsonl"
EXTRA = ("MathArena/hmmt_feb_2026", "MathArena/hmmt_feb_2025", "MathArena/smt_2025", "MathArena/brumo_2025",
         "MathArena/cmimc_2025")


def h16(text: str) -> set[str]:
    return {hashlib.sha256(t.encode("utf-8")).hexdigest()[:16] for t in (text, text.strip())}


def main() -> int:
    frozen = [r for r in csv.DictReader(open(FROZEN, encoding="utf-8"))]
    want = {r["problem_id"]: r["source"] for r in frozen}
    found: dict = {}
    for l in (WORK / "data" / "cc-v1" / "problems.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            p = json.loads(l)
            for h in h16(p["problem"]):
                if h in want:
                    found[h] = {"problem": p["problem"], "gold": int(p["gold"]), "via": "cc-v1 " + p["cc_id"]}
    for repo in EXTRA:
        if len(found) == len(want):
            break
        try:
            df, _ = bcp.load_repo(repo)
        except Exception as exc:  # noqa: BLE001
            print(f"{repo}: not available ({type(exc).__name__})")
            continue
        col = bcp.text_col(df)
        for _, r in df.iterrows():
            text = str(r[col])
            for h in h16(text):
                if h in want and h not in found:
                    g = ber.integer_answer(r.get("answer"))
                    if g is not None:
                        found[h] = {"problem": text, "gold": int(g), "via": repo}
    gold_meghna = {}
    if UNSCREENED.exists():
        for r in csv.DictReader(open(UNSCREENED, encoding="utf-8")):
            gold_meghna[r["problem_id"]] = r.get("answer")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="\n") as fh:
        for pid in want:
            if pid in found:
                f = found[pid]
                fh.write(json.dumps({"cc_id": pid, "problem_hash": pid, "source": want[pid], "gold": f["gold"],
                                     "problem": f["problem"], "via": f["via"]}, ensure_ascii=False) + "\n")
    missing = [p for p in want if p not in found]
    print(f"held-out problems with text: {len(found)}/{len(want)}; missing {missing}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
