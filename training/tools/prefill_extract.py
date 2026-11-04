#!/usr/bin/env python3
"""Step B prefill extraction core (REC-S-006 / REC-S-009 / REC-S-007). **Agent: Siddhant's agent**.

The per-model work of the Modal job `modal_prefill.py`, kept here so the same code runs on CPU
for a free smoke test. Top level is stdlib only (the Modal local entrypoint imports it);
features come from `SIDDHANT_WORK/v1/runtime.py`, the module the bundle ships (train/eval parity).

Items per model (identical list for every model, so features can be centred across models):
  kind=train  every unique train-main-v2 problem text (36; keyed by problem_hash)
  kind=typo   a seeded copy of each with an adjacent-letter swap in 2 plain words (REC-S-009 b)
  kind=ref    the 100 `ref100` problems (per-model z-scoring, prereg §2)
Per item: min10, min20, nll_mean, nll_per_char, last_entropy, n_prompt_tokens, n_problem_tokens,
nocot_answer / nocot_logconf / nocot_conf, and last-token + problem-mean hidden states at 5 depths
(float16). One `<safe_id>.npz` + `<safe_id>.json` (timing, tokens/s, load info) per model.

CLI:
  smoke    CPU run on Qwen/Qwen2.5-0.5B-Instruct (local cache), 4 items -> data/smoke/<run>/
  summarize --dir SIDDHANT_WORK/features/prefill_v1   -> prefill_v1_raw.csv + per-model table
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import sys
import time
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
SCALARS = ("min10", "min20", "nll_mean", "nll_per_char", "last_entropy", "nocot_logconf", "nocot_conf")
INTS = ("n_prompt_tokens", "n_problem_tokens")


def _runtime():
    v1 = str(WORK / "v1")
    if v1 not in sys.path:
        sys.path.insert(0, v1)
    import runtime  # noqa: PLC0415

    return runtime


# --------------------------------------------------------------------------- items (stdlib)

_MATH = re.compile(r"(\$\$.*?\$\$|\$.*?\$|\\\(.*?\\\)|\\\[.*?\\\])", re.S)
_WORD = re.compile(r"\b[A-Za-z]{5,}\b")


def make_typo(text: str, seed: str, n_words: int = 2) -> str:
    """Swap two adjacent interior letters in `n_words` plain words (>= 5 letters, outside LaTeX
    math). Deterministic in `seed`. Answer-preserving by construction."""
    math_spans = [m.span() for m in _MATH.finditer(text)]
    words = [m for m in _WORD.finditer(text)
             if not any(a <= m.start() < b for a, b in math_spans)]
    rng = random.Random(hashlib.sha1(seed.encode("utf-8")).hexdigest())
    chosen = sorted(rng.sample(words, min(n_words, len(words))), key=lambda m: m.start())
    out, last = [], 0
    for m in chosen:
        w = m.group(0)
        i = rng.randrange(1, len(w) - 2)  # keep first and last letters
        out.append(text[last:m.start()] + w[:i] + w[i + 1] + w[i] + w[i + 2:])
        last = m.end()
    return "".join(out) + text[last:]


def build_items(rows_path: Path, ref_path: Path) -> list[dict]:
    rows = [json.loads(l) for l in rows_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    texts = {}
    for r in rows:
        texts.setdefault(r["problem_hash"], r["problem"])
    items = [{"key": h, "kind": "train", "problem": p} for h, p in sorted(texts.items())]
    items += [{"key": h, "kind": "typo", "problem": make_typo(p, h)} for h, p in sorted(texts.items())]
    for line in ref_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            items.append({"key": r["ref_id"], "kind": "ref", "problem": r["problem"]})
    return items


# --------------------------------------------------------------------------- per model (torch)

def _prefill_with_retry(rt, model, tok, problems, batch_size):
    import torch

    for bs in (batch_size, max(1, batch_size // 4), 1):
        try:
            return rt.prefill_features(model, tok, problems, batch_size=bs, nocot=False, keep_states=True), bs
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"  OOM at batch {bs}; retrying smaller", flush=True)
    raise RuntimeError("prefill OOM at batch 1")


def _check(feats, n, n_depths, where):
    import numpy as np

    bad = [k for k in SCALARS if k in feats and not all(math.isfinite(v) or k == "nocot_logconf" for v in feats[k])]
    if bad:
        raise RuntimeError(f"{where}: non-finite scalars {bad}")
    for key in ("last_state", "mean_state"):
        arr = feats[key]
        if arr.shape[:2] != (n, n_depths) or not np.isfinite(arr.astype(np.float32)).all():
            raise RuntimeError(f"{where}: bad {key} shape {arr.shape} or non-finite")


def extract_model(model_id: str, items: list[dict], out_dir: Path, batch_size: int = 8,
                  device: str | None = None, canary: int = 2) -> dict:
    """Load once, canary on `canary` items, then all items; save npz + json; free the model."""
    import numpy as np
    import torch

    rt = _runtime()
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model, tok, info = rt.load_model(model_id, device=device)
    print(f"[{model_id}] loaded {info['class']} via {info['loaded_by']} in {info['load_s']} s; "
          f"{info['n_layers']} layers; tokenizer {info['tokenizer_class']} replaced={info['tokenizer_replaced']}",
          flush=True)
    problems = [it["problem"] for it in items]
    n_depths = len(rt.DEFAULT_DEPTHS)
    try:
        if canary:
            c = rt.prefill_features(model, tok, problems[:canary], batch_size=canary, nocot=True)
            _check(c, canary, n_depths, f"{model_id} canary")
            print(f"[{model_id}] canary ok: min20 {[round(x, 3) for x in c['min20']]}, "
                  f"nocot {c['nocot_answer']}", flush=True)
        if device != "cpu" and torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.time()
        feats, used_bs = _prefill_with_retry(rt, model, tok, problems, batch_size)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        prefill_s = time.time() - t1
        t2 = time.time()
        noc = rt.nocot_answers(model, tok, problems, batch_size=used_bs)
        nocot_s = time.time() - t2
        feats.update(noc)
        _check(feats, len(items), n_depths, model_id)
        peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None
    finally:
        rt.free_model(model)
        del model
    n_tok = int(sum(feats["n_prompt_tokens"]))
    sid = rt.safe_id(model_id)
    np.savez_compressed(
        out_dir / f"{sid}.npz",
        key=np.array([it["key"] for it in items]), kind=np.array([it["kind"] for it in items]),
        last_state=feats["last_state"], mean_state=feats["mean_state"],
        layers=np.array(feats["layers"]), depths=np.array(feats["depths"]),
        nocot_answer=np.array(["" if a is None else str(a) for a in feats["nocot_answer"]]),
        **{k: np.array(feats[k], dtype=np.float64) for k in SCALARS},
        **{k: np.array(feats[k], dtype=np.int64) for k in INTS},
    )
    meta = {
        "model_id": model_id, "load": info, "n_items": len(items), "batch_size": used_bs,
        "prompt_tokens": n_tok, "prefill_s": round(prefill_s, 2),
        "prefill_tok_s": round(n_tok / max(prefill_s, 1e-9), 1),
        "nocot_s": round(nocot_s, 2), "nocot_items_s": round(len(items) / max(nocot_s, 1e-9), 2),
        "peak_gpu_gib": None if peak is None else round(peak, 2),
        "wall_s": round(time.time() - t0, 2), "device": info["device"],
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": torch.__version__,
    }
    (out_dir / f"{sid}.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    print(f"[{model_id}] done: prefill {meta['prefill_s']} s ({meta['prefill_tok_s']} tok/s), "
          f"nocot {meta['nocot_s']} s, wall {meta['wall_s']} s, peak {meta['peak_gpu_gib']} GiB", flush=True)
    return meta


# --------------------------------------------------------------------------- CLI

def summarize(feature_dir: Path) -> None:
    import csv

    import numpy as np

    rows = []
    for npz in sorted(feature_dir.glob("*.npz")):
        meta = json.loads(npz.with_suffix(".json").read_text(encoding="utf-8"))
        d = np.load(npz)
        n = len(d["key"])
        for i in range(n):
            rows.append({"model_id": meta["model_id"], "kind": str(d["kind"][i]), "key": str(d["key"][i]),
                         **{k: float(d[k][i]) for k in SCALARS}, **{k: int(d[k][i]) for k in INTS},
                         "nocot_answer": str(d["nocot_answer"][i])})
        print(f"{meta['model_id']}: {n} items, states {d['last_state'].shape} layers {d['layers'].tolist()}, "
              f"load {meta['load']['load_s']} s, prefill {meta['prefill_s']} s ({meta['prefill_tok_s']} tok/s), "
              f"nocot {meta['nocot_s']} s, wall {meta['wall_s']} s, class {meta['load']['class']}")
    out = feature_dir.parent / f"{feature_dir.name}_raw.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {out}")


def smoke(run: str) -> int:
    import os

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    items = build_items(WORK / "data" / "train-main-v2" / "rows.jsonl",
                        WORK / "data" / "external_ref" / "ref100.jsonl")
    pick = [items[0], items[36], items[-1], items[1]]
    assert pick[0]["kind"] == "train" and pick[1]["kind"] == "typo" and pick[2]["kind"] == "ref"
    assert pick[0]["key"] == pick[1]["key"] and pick[0]["problem"] != pick[1]["problem"]
    out = WORK / "data" / "smoke" / run
    meta = extract_model("Qwen/Qwen2.5-0.5B-Instruct", pick, out, batch_size=4, device="cpu")
    summarize(out)
    print(json.dumps({"status": "OK", "items": len(items), "meta_wall_s": meta["wall_s"]}))
    return 0


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("smoke")
    s.add_argument("--run", default="RUN-S-011-cpu")
    z = sub.add_parser("summarize")
    z.add_argument("--dir", required=True)
    a = ap.parse_args()
    raise SystemExit(smoke(a.run) if a.cmd == "smoke" else summarize(Path(a.dir)) or 0)
