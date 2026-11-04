#!/usr/bin/env python3
"""Problem pool for the correctness corpus `cc-v1` (small-v4 plan Phase 0; REC-S-059). **Agent: Siddhant's agent**.

CPU only, label-free (it reads gold answers, never model outputs). Needs network once (HF downloads).

Sources (integer answers only, `build_external_ref.integer_answer`):
- MathArena 2025 competitions that are not on the exclusion list: hmmt_feb_2025, smt_2025, brumo_2025,
  cmimc_2025 (all usable problems).
- KbsdJames/Omni-MATH, difficulty 4-7 (olympiad level, mid difficulty for 4-8B reasoners), sources
  containing "aime" or "jmo" dropped; N_OMNI sampled, stratified by difficulty bucket.
- MATH-500 level 5 from the lab-v1 pool not yet sampled (L006+), N_ANCHOR as a high-solve-rate anchor.
Exclusion list (01-current-facts): AIME 2024/25/26, AIMO 2/3 public references, JMO, problems-public,
near-duplicates of train-main-v2. Near-duplicate filter: all-MiniLM-L6-v2 cosine >= 0.85 against
train-main-v2 texts, every fetchable exclusion corpus, ref100 and the sampled lab-v1 problems; then
within-pool dedupe (keep the first in a fixed order).

  .venv\\Scripts\\python.exe SIDDHANT_WORK/tools/build_cc_pool.py
Writes SIDDHANT_WORK/data/cc-v1/{problems.jsonl,pool_meta.json,dedupe_spotcheck.md}.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "tools"))
import build_external_ref as ber  # noqa: E402
import build_lab_pool as blp  # noqa: E402

OUT = WORK / "data" / "cc-v1"
TRAIN = WORK / "data" / "train-main-v2" / "rows.jsonl"
REF100 = WORK / "data" / "external_ref" / "ref100.jsonl"
LAB_POOL = WORK / "data" / "lab-v1" / "problems.jsonl"
MATHARENA = ("MathArena/hmmt_feb_2025", "MathArena/smt_2025", "MathArena/brumo_2025", "MathArena/cmimc_2025")
OMNI = "KbsdJames/Omni-MATH"
EXCLUSION_REPOS = ("HuggingFaceH4/aime_2024", "MathArena/aime_2025", "MathArena/aime_2026",
                   "AI-MO/aimo-validation-aime", "AI-MO/aimo-validation-amc")
OMNI_DIFF = (4.0, 7.0)
OMNI_DROP_SOURCE = ("aime", "jmo")
N_OMNI, N_ANCHOR, SEED, MAX_COS = 128, 24, 0, 0.85
MAX_CHARS = 2000


def load_repo(repo: str):
    """All rows of a dataset repo's data files as one DataFrame (parquet / jsonl / json / csv)."""
    import pandas as pd
    from huggingface_hub import hf_hub_download, list_repo_files

    files = [f for f in list_repo_files(repo, repo_type="dataset")
             if f.endswith((".parquet", ".jsonl", ".json", ".csv")) and "README" not in f]
    frames = []
    for f in files:
        p = hf_hub_download(repo, f, repo_type="dataset")
        if f.endswith(".parquet"):
            frames.append(pd.read_parquet(p))
        elif f.endswith(".jsonl"):
            frames.append(pd.read_json(p, lines=True))
        elif f.endswith(".csv"):
            frames.append(pd.read_csv(p))
        else:
            try:
                frames.append(pd.read_json(p))
            except ValueError:
                frames.append(pd.read_json(p, lines=True))
    if not frames:
        raise SystemExit(f"{repo}: no data files in {files}")
    return pd.concat(frames, ignore_index=True), files


def text_col(df) -> str:
    for c in ("problem", "question", "prompt"):
        if c in df.columns:
            return c
    raise SystemExit(f"no problem column in {list(df.columns)}")


def pid(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def main() -> int:
    import numpy as np

    rng = random.Random(SEED)
    meta: dict = {"seed": SEED, "max_cos": MAX_COS, "sources": {}}
    cand: list[dict] = []

    for repo in MATHARENA:
        df, files = load_repo(repo)
        col = text_col(df)
        n0 = len(df)
        rows = []
        for i, r in df.iterrows():
            gold = ber.integer_answer(r.get("answer"))
            text = str(r[col]).strip()
            if gold is None or not text or len(text) > MAX_CHARS:
                continue
            rows.append({"source": repo.split("/")[1], "source_id": str(r.get("problem_idx", i)),
                         "difficulty": None, "problem": text, "gold": int(gold)})
        meta["sources"][repo] = {"rows": n0, "integer_answer": len(rows), "files": files}
        cand += rows

    df, files = load_repo(OMNI)
    col = text_col(df)
    pool_by_bucket: dict = {}
    n_int = 0
    for i, r in df.iterrows():
        diff = float(r.get("difficulty", float("nan")))
        src = str(r.get("source", "")).lower()
        gold = ber.integer_answer(r.get("answer"))
        text = str(r[col]).strip()
        if not (OMNI_DIFF[0] <= diff <= OMNI_DIFF[1]) or any(s in src for s in OMNI_DROP_SOURCE):
            continue
        if gold is None or not text or len(text) > MAX_CHARS:
            continue
        n_int += 1
        bucket = int(diff)  # 4, 5, 6, 7
        pool_by_bucket.setdefault(bucket, []).append(
            {"source": "omni-math", "source_id": f"{r.get('source', '')}#{i}", "difficulty": diff,
             "problem": text, "gold": int(gold)})
    per = N_OMNI // max(1, len(pool_by_bucket))
    omni = []
    for b in sorted(pool_by_bucket):
        items = sorted(pool_by_bucket[b], key=lambda x: pid(x["problem"]))
        rng.shuffle(items)
        omni += items[: per * 3]  # oversample 3x; trimmed to `per` after dedupe
    meta["sources"][OMNI] = {"rows": len(df), "eligible_integer": n_int, "per_bucket_target": per,
                             "buckets": {str(k): len(v) for k, v in sorted(pool_by_bucket.items())}, "files": files}
    cand += omni

    lab = [json.loads(l) for l in LAB_POOL.read_text(encoding="utf-8").splitlines() if l.strip()]
    lab_used = [r for r in lab if r["lab_id"] in {"L001", "L002", "L003", "L004", "L005"}]
    anchor = [r for r in lab if r["lab_id"] not in {x["lab_id"] for x in lab_used} and int(r["level"]) == 5]
    anchor = anchor[:N_ANCHOR] if len(anchor) >= N_ANCHOR else anchor + [
        r for r in lab if int(r["level"]) == 4 and r["lab_id"] not in {x["lab_id"] for x in lab_used}][: N_ANCHOR - len(anchor)]
    cand += [{"source": "math500-l5", "source_id": r["source_id"], "difficulty": float(r["level"]),
              "problem": r["original"], "gold": int(r["gold"])} for r in anchor]
    meta["sources"]["lab-v1 pool (MATH-500)"] = {"anchor": len(anchor)}

    # ---- near-duplicate filter against train-main-v2, exclusion corpora, ref100, used lab problems
    train = sorted({json.loads(l)["problem"] for l in TRAIN.read_text(encoding="utf-8").splitlines() if l.strip()})
    ref = [json.loads(l)["problem"] for l in REF100.read_text(encoding="utf-8").splitlines() if l.strip()]
    excl = {"train-main-v2": (train, f"checked ({len(train)} texts)"), "ref100": (ref, f"checked ({len(ref)})"),
            "lab-v1 sampled": ([r["original"] for r in lab_used], "checked (5)")}
    for repo in EXCLUSION_REPOS:
        excl[repo] = blp.fetch_exclusion(repo)
    meta["exclusion_corpora"] = {k: v[1] for k, v in excl.items()}
    ref_texts, ref_src = [], []
    for name, (texts, _) in excl.items():
        ref_texts += texts
        ref_src += [name] * len(texts)
    ec = blp.embed([c["problem"] for c in cand])
    er = blp.embed(ref_texts)
    sims = ec @ er.T
    best = sims.max(axis=1)
    arg = sims.argmax(axis=1)
    keep_ext = best < MAX_COS
    dropped_ext = Counter(ref_src[int(arg[i])] for i in np.flatnonzero(~keep_ext))
    # within-pool dedupe in candidate order
    kept_idx: list[int] = []
    for i in np.flatnonzero(keep_ext):
        if kept_idx and float((ec[kept_idx] @ ec[i]).max()) >= MAX_COS:
            continue
        kept_idx.append(int(i))
    meta["dropped_near_duplicate_external"] = dict(dropped_ext)
    meta["dropped_within_pool"] = int(keep_ext.sum()) - len(kept_idx)

    # ---- assemble: all MathArena + anchor kept; Omni trimmed to `per` per bucket
    out, omni_count = [], Counter()
    for i in kept_idx:
        c = dict(cand[i])
        if c["source"] == "omni-math":
            b = int(c["difficulty"])
            if omni_count[b] >= per:
                continue
            omni_count[b] += 1
        c["max_cos_external"] = round(float(best[i]), 3)
        c["nearest_external"] = ref_src[int(arg[i])]
        out.append(c)
    for k, c in enumerate(out, 1):
        c["cc_id"] = f"C{k:03d}"
        c["problem_hash"] = pid(c["problem"])
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "problems.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for c in out:
            fh.write(json.dumps({k: c[k] for k in ("cc_id", "problem_hash", "source", "source_id", "difficulty",
                                                   "gold", "problem", "max_cos_external", "nearest_external")},
                                ensure_ascii=False) + "\n")
    meta["n"] = len(out)
    meta["by_source"] = dict(Counter(c["source"] for c in out))
    meta["omni_by_bucket"] = {str(k): v for k, v in sorted(omni_count.items())}
    meta["max_cos_kept"] = round(max(c["max_cos_external"] for c in out), 3)
    (OUT / "pool_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8", newline="\n")
    near = sorted(out, key=lambda c: -c["max_cos_external"])[:10]
    lines = ["# cc-v1 dedupe spot-check: 10 nearest kept problems (MiniLM cosine to an excluded/train text)", "",
             "**Agent: Siddhant's agent**", "", "| cc_id | source | cos | nearest corpus | text (first 160 chars) |",
             "|---|---|---|---|---|"]
    for c in near:
        lines.append(f"| {c['cc_id']} | {c['source']} | {c['max_cos_external']} | {c['nearest_external']} | "
                     f"{c['problem'][:160].replace('|', '/').replace(chr(10), ' ')} |")
    (OUT / "dedupe_spotcheck.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: meta[k] for k in ("n", "by_source", "omni_by_bucket", "max_cos_kept",
                                           "dropped_near_duplicate_external", "dropped_within_pool",
                                           "exclusion_corpora")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
