"""Build docs/data/codabench_submissions.csv from the working folder's submission ledger.

Run from the working repository (it reads SIDDHANT_WORK/SUBMISSION_LOGS/submissions.jsonl, which is not in the
public release). The CSV it writes is what the extended report and its figures cite.

    python docs/data/build_submissions_csv.py
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEDGER = next((p / "SUBMISSION_LOGS" / "submissions.jsonl" for p in HERE.parents
               if (p / "SUBMISSION_LOGS" / "submissions.jsonl").is_file()), None)   # found in SIDDHANT_WORK/

# Method of each upload, in plain words (from the ledger notes and the decision files).
METHOD = {
    "always-true": "constant: every case robust (19-case val, before the Small track split)",
    "small-v1": "constant always-true + log-only GPU throughput probe",
    "small-v2": "RA: hesitation rate + min answer-token probability, per-model normalisers frozen on train",
    "small-v3": "RA + centred Min-K% familiarity (B1), global 2,700 s budget",
    "small-v3-1": "RA + global 2,700 s budget (small-v2's rule, B1 removed)",
    "small-always-false": "constant: every case non-robust",
    "small-j1": "V: gpt-oss-120b judge, mean P(yes) on S1 and S2",
    "small-vj5": "equal-weight mean of z-scored RA, V and answer agreement",
}


def main() -> int:
    if LEDGER is None:
        raise SystemExit("SUBMISSION_LOGS/submissions.jsonl not found: run this from the working repository; "
                         "its output, codabench_submissions.csv, is already in docs/data/")
    rows = []
    for line in LEDGER.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        cb = d.get("codabench")
        if not cb:
            continue
        note = d.get("note") or ""
        if note.startswith("CORRECTION"):
            continue  # same upload as the line before; only the wording of the note changed
        sid = cb.get("submission_id")
        if sid is None:
            m = re.search(r"Codabench (\d{6})", note)
            sid = m.group(1) if m else ""
        n = int(cb["n_cases"])
        correct = round(float(cb["accuracy"]) * n)
        uploaded = d["logged_at"][:10]
        m = re.search(r"uploaded (\d{4}-\d{2}-\d{2})", note)
        if m:
            uploaded = m.group(1)
        rows.append({
            "date": uploaded,
            "name": d["name"],
            "codabench_id": sid,
            "n_cases": n,
            "correct": correct,
            "accuracy": round(float(cb["accuracy"]), 4),
            "method": METHOD.get(d["name"], ""),
        })
    out = HERE / "codabench_submissions.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
