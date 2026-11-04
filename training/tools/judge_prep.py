#!/usr/bin/env python3
"""Decode the stored E1 traces into judge inputs (REC-S-064). **Agent: Siddhant's agent**. CPU, $0, label-free.

train: features/oracle_v1/<sid>/{samples.jsonl.gz,traces.npz} (RUN-S-012), k 0..3, first 4,096 generated ids
dev  : features/cc_v1/dev/<sid>/chunk_*.jsonl.gz (RUN-S-068, Meghna's 60 development problems), k 0..3, 4,096 ids
Same windows as the bundle's E1 (K 4 x cap 4,096) and as modal_r4.load_items. Decoding uses the local tokenizers
(`runtime.load_tokenizer`, offline) with special tokens removed. No labels are read.

  .venv\\Scripts\\python.exe SIDDHANT_WORK/tools/judge_prep.py
Writes data/judge-v1/items.jsonl.gz: one line per case {key, src, model_id, case_id, problem, traces[K]}.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "v1"))
import runtime as rt  # noqa: E402

MODELS = ("Qwen/Qwen3.5-4B", "Skywork/Skywork-OR1-Math-7B", "allenai/Olmo-3-7B-Think",
          "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B")
K, CAP = 4, 4096
OUT = WORK / "data" / "judge-v1" / "items.jsonl.gz"


def sid(m: str) -> str:
    return m.replace("/", "__")


def texts() -> dict:
    dev = {}
    for line in (WORK / "data" / "dev-meghna" / "problems.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            dev[r["cc_id"]] = r["problem"]
    train_lines = [x for x in (WORK / "data" / "train-main-v2" / "rows_small.jsonl").read_text(encoding="utf-8")
                   .splitlines() if x.strip()]
    return {"dev": dev, "train": {str(i): json.loads(l)["problem"] for i, l in enumerate(train_lines)}}


def gens(src: str, m: str) -> dict:
    """{case_id: [(k, ids)]} with k < K and ids cut to CAP."""
    by: dict = {}
    if src == "train":
        d = WORK / "features" / "oracle_v1" / sid(m)
        with gzip.open(d / "samples.jsonl.gz", "rt", encoding="utf-8") as fh:
            recs = [json.loads(l) for l in fh if l.strip()]
        z = np.load(d / "traces.npz")
        ids, off = z["tok_ids"], z["offsets"]
        if len(off) != len(recs) + 1:
            raise RuntimeError(f"{m}: {len(recs)} records vs {len(off)} offsets")
        for i, r in enumerate(recs):
            if int(r["k"]) < K:
                by.setdefault(str(int(r["row_idx"])), []).append((int(r["k"]), ids[off[i]:off[i + 1]][:CAP].tolist()))
    else:
        for f in sorted((WORK / "features" / "cc_v1" / "dev" / sid(m)).rglob("chunk_*.jsonl.gz")):
            with gzip.open(f, "rt", encoding="utf-8") as fh:
                for s in [json.loads(x) for x in fh if x.strip()][1:]:  # line 0 is the chunk header
                    if int(s["k"]) < K:
                        by.setdefault(s["cc_id"], []).append((int(s["k"]), list(s["tok_ids"])[:CAP]))
    return by


def main() -> int:
    tx = texts()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    n, chars = 0, []
    with gzip.open(OUT, "wt", encoding="utf-8") as fh:
        for m in MODELS:
            tok, info = rt.load_tokenizer(m)
            for src in ("train", "dev"):
                by = gens(src, m)
                for cid, v in sorted(by.items()):
                    traces = [tok.decode(g, skip_special_tokens=True) for _, g in sorted(v)]
                    chars += [len(t) for t in traces]
                    fh.write(json.dumps({"key": f"{src}|{m}|{cid}", "src": src, "model_id": m, "case_id": cid,
                                         "problem": tx[src][cid], "traces": traces}) + "\n")
                    n += 1
                print(f"{m} {src}: {len(by)} cases, samples per case {sorted({len(v) for v in by.values()})}"
                      f" (tokenizer_replaced={info.get('tokenizer_replaced')})", flush=True)
    print(f"wrote {n} cases to {OUT}; chars per trace mean {np.mean(chars):.0f}, max {max(chars)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
