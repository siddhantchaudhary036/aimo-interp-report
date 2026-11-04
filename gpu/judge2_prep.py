"""Build the G1 judge items (label-free). **Agent: Siddhant's agent** (2026-11-03).

Sources (all K=4 traces cut to the first 4,096 generated tokens, decoded with runtime.load_tokenizer):
  lab   = features/cc_v1/heldout (Meghna's 26 frozen clean-lab problems x Qwen / Skywork / DeepSeek; RUN-S-063)
  dev   = features/cc_v1/dev     (leaked development split; comparison only)
  train = features/oracle_v1     (train-main-v2 small rows; first 4 samples)
Each item carries `qset`: "full" (v1 C1-C4 + S1-S6 + Q1 + Q2) for lab, "new" (Q1 + Q2) for dev and train, plus one
problem-only Q3 request per case. Writes writeup/gpu/data/items_v2.jsonl.gz and golds_v2.json (per-sample gold
correctness, kept out of the Modal image).
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE.parent.parent
sys.path[:0] = [str(WORK / "v1"), str(WORK / "tools")]
import runtime as rt  # noqa: E402
import judge_prep as jp  # noqa: E402

MODELS3 = ("Qwen/Qwen3.5-4B", "Skywork/Skywork-OR1-Math-7B", "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B")
MODELS4 = MODELS3 + ("allenai/Olmo-3-7B-Think",)
K, CAP = 4, 4096
OUT = HERE / "data" / "items_v2.jsonl.gz"


def chunks(phase: str, m: str) -> dict:
    by: dict = {}
    for f in sorted((WORK / "features" / "cc_v1" / phase / jp.sid(m)).rglob("chunk_*.jsonl.gz")):
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for s in [json.loads(x) for x in fh if x.strip()][1:]:
                if int(s["k"]) < K:
                    by.setdefault(s["cc_id"], []).append((int(s["k"]), list(s["tok_ids"])[:CAP], bool(s["correct"])))
    return by


def main() -> int:
    held = {json.loads(l)["cc_id"]: json.loads(l)["problem"]
            for l in (WORK / "data" / "heldout-meghna" / "problems.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    tx = jp.texts()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    golds, n = {}, 0
    with gzip.open(OUT, "wt", encoding="utf-8") as fh:
        for m in MODELS4:
            tok, info = rt.load_tokenizer(m)
            plan = [("train", None)] + ([("lab", "heldout"), ("dev", "dev")] if m in MODELS3 else [])
            for src, phase in plan:
                if src == "train":
                    by = {cid: [(k, g, None) for k, g in v] for cid, v in jp.gens("train", m).items()}
                    text = tx["train"]
                else:
                    by = chunks(phase, m)
                    text = held if src == "lab" else tx["dev"]
                for cid, v in sorted(by.items()):
                    v = sorted(v)
                    traces = [tok.decode(g, skip_special_tokens=True) for _, g, _ in v]
                    key = f"{src}|{m}|{cid}"
                    fh.write(json.dumps({"key": key, "src": src, "model_id": m, "case_id": cid, "problem": text[cid],
                                         "traces": traces, "qset": "full" if src == "lab" else "new"}) + "\n")
                    golds[key] = [c for _, _, c in v]
                    n += 1
                print(f"{m} {src}: {len(by)} cases (tokenizer_replaced={info.get('tokenizer_replaced')})", flush=True)
    (HERE / "data" / "golds_v2.json").write_text(json.dumps(golds), encoding="utf-8")
    print(f"wrote {n} items to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
