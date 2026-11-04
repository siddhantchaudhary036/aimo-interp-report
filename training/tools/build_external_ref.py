#!/usr/bin/env python3
"""External reference set `ref100` for per-model z-scoring of prefill arms (REC-S-006 step 6).

**Agent: Siddhant's agent**. Prereg §2: MATH-500 levels 4-5 with an integer answer, TF-IDF
cosine < 0.8 against every train-main-v2 problem, 100 sampled with seed 0. MATH-500 is not on
the exclusion list (AIME 2024/25/26, AIMO 2/3 public, JMO, problems-public).

Run from the repo root (CPU, needs network once):
  .venv\\Scripts\\python.exe SIDDHANT_WORK/tools/build_external_ref.py
Writes SIDDHANT_WORK/data/external_ref/ref100.jsonl (+ ref100_meta.json).
"""
from __future__ import annotations

import json
import random
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
OUT = WORK / "data" / "external_ref"
TRAIN = WORK / "data" / "train-main-v2" / "rows.jsonl"
N, SEED, MAX_COS = 100, 0, 0.8


def integer_answer(ans: str):
    s = str(ans).strip().replace(",", "").replace("$", "")
    if s.startswith("\\boxed{") and s.endswith("}"):
        s = s[7:-1]
    try:
        return int(s)
    except ValueError:
        return None


def main() -> None:
    from huggingface_hub import hf_hub_download
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    path = hf_hub_download("HuggingFaceH4/MATH-500", "test.jsonl", repo_type="dataset")
    pool = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    cand = [r for r in pool if int(r["level"]) >= 4 and integer_answer(r["answer"]) is not None]
    train = sorted({json.loads(l)["problem"] for l in TRAIN.read_text(encoding="utf-8").splitlines() if l.strip()})
    vec = TfidfVectorizer().fit([r["problem"] for r in cand] + train)
    cos = cosine_similarity(vec.transform([r["problem"] for r in cand]), vec.transform(train)).max(axis=1)
    kept = [r for r, c in zip(cand, cos) if c < MAX_COS]
    sample = random.Random(SEED).sample(kept, N)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "ref100.jsonl").open("w", encoding="utf-8") as fh:
        for r in sample:
            fh.write(json.dumps({"ref_id": r["unique_id"], "problem": r["problem"],
                                 "answer": integer_answer(r["answer"]), "level": int(r["level"]),
                                 "subject": r["subject"]}, ensure_ascii=False) + "\n")
    meta = {"source": "HuggingFaceH4/MATH-500 test.jsonl", "pool": len(pool), "level45_int": len(cand),
            "dropped_dedupe": len(cand) - len(kept), "max_cos_threshold": MAX_COS,
            "max_cos_kept": round(float(max(c for c in cos if c < MAX_COS)), 3), "n": N, "seed": SEED}
    (OUT / "ref100_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(meta)


if __name__ == "__main__":
    main()
