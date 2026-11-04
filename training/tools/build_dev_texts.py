#!/usr/bin/env python3
"""Texts of Meghna's 60-problem development split (leaked sources), for the small-v5 R4 comparison. **Agent: Siddhant's agent**.

CPU, label-free. DEVELOPMENT ONLY (corrections log 2026-10-12, Meghna): these problems are on the leak list. They
may be used only to compare / choose indicators; nothing fit on them ships, no text, feature or label goes in a
bundle, and every use is disclosed in the report. Output lives under the gitignored data/ folder.

Matches development_split.csv problem_id (= sha256(text)[:16]) against the public copies of the leaked sources.

  .venv\\Scripts\\python.exe SIDDHANT_WORK/tools/build_dev_texts.py
Writes SIDDHANT_WORK/data/dev-meghna/problems.jsonl (cc_id = problem_id, problem, source, gold if known).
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

DEV = ROOT / "MEGHNA_WORK" / "experiments" / "03-label-lab" / "development_split.csv"
OUT = WORK / "data" / "dev-meghna" / "problems.jsonl"
REPOS = ("MathArena/aime_2025", "MathArena/aime_2026", "AI-MO/aimo-validation-aime", "AI-MO/aimo-validation-amc",
         "HuggingFaceH4/aime_2024")


def hashes(text: str) -> set[str]:
    return {hashlib.sha256(t.encode("utf-8")).hexdigest()[:16] for t in (text, text.strip())}


def main() -> int:
    want = {}
    for r in csv.DictReader(open(DEV, encoding="utf-8")):
        want[r["problem_id"]] = r["source"]
    found = {}
    for repo in REPOS:
        try:
            df, _ = bcp.load_repo(repo)
        except Exception as exc:  # noqa: BLE001
            print(f"{repo}: not available ({type(exc).__name__})")
            continue
        col = bcp.text_col(df)
        for _, r in df.iterrows():
            text = str(r[col])
            for h in hashes(text):
                if h in want and h not in found:
                    g = ber.integer_answer(r.get("answer"))
                    found[h] = {"problem": text, "gold": int(g) if g is not None else None, "via": repo}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="\n") as fh:
        for pid, src in want.items():
            if pid in found:
                f = found[pid]
                fh.write(json.dumps({"cc_id": pid, "problem_hash": pid, "source": src, "gold": f["gold"] if f["gold"] is not None else -1,
                                     "problem": f["problem"], "via": f["via"], "split_role": "development_only"},
                                    ensure_ascii=False) + "\n")
    print(f"development problems with text: {len(found)}/{len(want)}; missing {[p for p in want if p not in found][:10]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
