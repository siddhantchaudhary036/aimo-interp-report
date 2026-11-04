"""Modal app `aimo-states-v1`: teacher-forced reasoning states for the v4 probe (plan Phase 2; REC-S-059).

**Agent: Siddhant's agent.** Eval HF stack (torch 2.12.1, transformers 5.13.0, `runtime.load_model` bf16) so
the states match what the bundle computes. One L4 container per model, fanned out by one CPU driver (a
detached app keeps only the last triggered function alive). Reads stored generations from the
`aimo-features` Volume and writes one npz per (model, source):

  sources: cc_smoke / cc_full  -> /out/cc_v1/{smoke,full}/<sid>/**/chunk_*.jsonl.gz (tok_ids = first 4,096 ids)
           oracle              -> /out/oracle_v1/<sid>/{samples.jsonl.gz,traces.npz} (train-main-v2, RUN-S-012)
           lab                 -> /out/lab_v1/<sid>/w1/chunk_*.jsonl.gz, feature samples (RUN-S-039)
  output:  /out/states_v1/<sid>/<source>.npz with states [n, P, D, H] fp16, valid [n, P], ids, k, n_prompt

Prompts are rebuilt with runtime.build_prompt / encode_prompt (the same ids vLLM was fed); the oracle
prompt length is checked against the stored n_prompt_tokens.

  modal run --detach SIDDHANT_WORK/tools/modal_states.py --run-id RUN-S-0xx --sources cc_smoke,oracle,lab
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

TOOLS = Path(__file__).resolve().parent
WORK = TOOLS.parent
HF_CACHE, OUT = "/hf-cache", "/out"
MODELS = (
    "Qwen/Qwen3.5-4B",
    "Skywork/Skywork-OR1-Math-7B",
    "allenai/Olmo-3-7B-Think",
    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
)
GPU = "L4"
TIMEOUT_S = 60 * 60
_ENV = {"HF_HOME": HF_CACHE, "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}

eval_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.12.1", "transformers==5.13.0", "accelerate==1.13.0", "safetensors==0.8.0",
                 "tokenizers==0.22.2", "huggingface-hub==1.22.0", "numpy")
    .env(_ENV)
    .add_local_dir(str(WORK / "v1"), "/root/work/v1", ignore=["__pycache__", "*.pyc"])
    .add_local_file(str(TOOLS / "trace_states.py"), "/root/work/tools/trace_states.py")
)
hf_vol = modal.Volume.from_name("aimo-hf-cache")
out_vol = modal.Volume.from_name("aimo-features", create_if_missing=True)
app = modal.App("aimo-states-v1")


def _sid(model_id: str) -> str:
    return model_id.replace("/", "__")


def _read_chunks(paths):
    import gzip

    rows = []
    for p in sorted(paths):
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            lines = [json.loads(l) for l in fh if l.strip()]
        rows += lines[1:]
    return rows


def _items_for(source: str, model_id: str, texts: dict, rt, tok):
    """[(key, k, prompt_ids, gen_ids)] for one source; texts maps an id to its problem text."""
    import numpy as np

    sid = _sid(model_id)
    items = []
    if source.startswith("cc_"):
        phase = source.split("_", 1)[1]
        for s in _read_chunks((Path(OUT) / "cc_v1" / phase / sid).rglob("chunk_*.jsonl.gz")):
            p = rt.encode_prompt(tok, rt.build_prompt(tok, texts["cc"][s["cc_id"]]))
            items.append((s["cc_id"], int(s["k"]), p, s["tok_ids"]))
    elif source == "oracle":
        import gzip

        d = Path(OUT) / "oracle_v1" / sid
        with gzip.open(d / "samples.jsonl.gz", "rt", encoding="utf-8") as fh:
            recs = [json.loads(l) for l in fh if l.strip()]
        z = np.load(d / "traces.npz")
        tok_ids, off = z["tok_ids"], z["offsets"]
        for i, r in enumerate(recs):
            text = texts["oracle"][str(r["row_idx"])]
            p = rt.encode_prompt(tok, rt.build_prompt(tok, text))
            if len(p) != int(r["n_prompt_tokens"]):
                raise RuntimeError(f"{model_id} oracle row {r['row_idx']}: prompt {len(p)} != stored {r['n_prompt_tokens']}")
            items.append((f"R{int(r['row_idx']):03d}", int(r["k"]), p, tok_ids[off[i]:off[i + 1]][:1024].tolist()))
    elif source == "lab":
        for s in _read_chunks((Path(OUT) / "lab_v1" / sid / "w1").glob("chunk_*.jsonl.gz")):
            if s.get("kind") != "feature" or not s.get("tok_ids"):
                continue
            p = rt.encode_prompt(tok, rt.build_prompt(tok, texts["lab"][s["lab_id"]]))
            items.append((s["lab_id"], int(s["k"]), p, s["tok_ids"]))
    else:
        raise ValueError(source)
    return items


@app.function(image=eval_image, gpu=GPU, cpu=4, memory=32768, timeout=TIMEOUT_S,
              volumes={HF_CACHE: hf_vol, OUT: out_vol})
def states(model_id: str, sources: list[str], texts: dict) -> dict:
    import time

    import numpy as np
    import torch

    sys.path.insert(0, "/root/work/v1")
    sys.path.insert(0, "/root/work/tools")
    import runtime as rt
    import trace_states as ts

    sid = _sid(model_id)
    out_dir = Path(OUT) / "states_v1" / sid
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model, tok, info = rt.load_model(model_id, device="cuda")
    log = {"model_id": model_id, "load_s": round(time.time() - t0, 1), "sources": {}}
    for src in sources:
        path = out_dir / f"{src}.npz"
        if path.exists():
            log["sources"][src] = "exists"
            continue
        items = _items_for(src, model_id, texts, rt, tok)
        if not items:
            log["sources"][src] = "no items"
            continue
        t1 = time.time()
        bs = 8
        while True:
            try:
                res = ts.extract(model, [(p, g) for _, _, p, g in items], batch_size=bs, pad_id=tok.pad_token_id)
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if bs == 1:
                    raise
                bs = max(1, bs // 2)
        n_tok = sum(len(p) + min(len(g), 1024) for _, _, p, g in items)
        np.savez_compressed(path, states=res["states"], valid=res["valid"], ids=np.array([i[0] for i in items]),
                            k=np.array([i[1] for i in items], dtype=np.int32),
                            n_prompt=np.array(res["n_prompt"], dtype=np.int32), layers=np.array(res["layers"]),
                            depths=np.array(res["depths"]), positions=np.array(res["positions"]))
        out_vol.commit()
        dt = time.time() - t1
        log["sources"][src] = {"n": len(items), "s": round(dt, 1), "tok_s": round(n_tok / dt, 1), "batch": bs,
                               "finite": bool(np.isfinite(res["states"].astype(np.float32)).all()),
                               "shape": list(res["states"].shape)}
        print(f"[{model_id}] {src}: {log['sources'][src]}", flush=True)
    model = tok = None
    rt.free_model(None)
    log["total_s"] = round(time.time() - t0, 1)
    (out_dir / "timing.json").write_text(json.dumps(log, indent=1))
    out_vol.commit()
    return log


@app.function(image=eval_image, cpu=1, memory=2048, timeout=TIMEOUT_S + 15 * 60, volumes={OUT: out_vol})
def driver(run_id: str, models: list[str], sources: list[str], texts: dict) -> dict:
    results = []
    for m, res in zip(models, states.starmap([(m, sources, texts) for m in models], return_exceptions=True,
                                             wrap_returned_exceptions=False)):
        if isinstance(res, BaseException):
            res = {"model_id": m, "error": f"{type(res).__name__}: {str(res)[:800]}"}
        results.append(res)
        print(f"[driver] {json.dumps(res, default=str)[:800]}", flush=True)
    path = Path(OUT) / "states_v1" / f"summary_{run_id}.json"
    path.write_text(json.dumps({"run_id": run_id, "results": results}, indent=1, default=str))
    out_vol.commit()
    return {"run_id": run_id, "results": results}


def _texts() -> dict:
    cc = {json.loads(l)["cc_id"]: json.loads(l)["problem"]
          for l in (WORK / "data" / "cc-v1" / "problems.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    oracle = {str(i): json.loads(l)["problem"] for i, l in enumerate(
        x for x in (WORK / "data" / "train-main-v2" / "rows_small.jsonl").read_text(encoding="utf-8").splitlines() if x.strip())}
    lab = {json.loads(l)["lab_id"]: json.loads(l)["original"]
           for l in (WORK / "data" / "lab-v1" / "problems.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    return {"cc": cc, "oracle": oracle, "lab": lab}


def _check_ledger(run_id: str) -> None:
    ledger = WORK / "compute_ledger.jsonl"
    rows = [json.loads(l) for l in ledger.read_text(encoding="utf-8").splitlines() if l.strip()] \
        if ledger.exists() else []
    hit = [r for r in rows if r.get("run_id") == run_id]
    if not hit or hit[-1].get("actual_dollars") is not None:
        raise SystemExit(f"refusing to launch: no open ledger estimate for {run_id}")


@app.local_entrypoint()
def main(run_id: str, sources: str = "cc_smoke,oracle,lab", models: str = ",".join(MODELS)):
    _check_ledger(run_id)
    src = [s for s in sources.split(",") if s]
    mods = [m for m in models.split(",") if m]
    h = driver.spawn(run_id, mods, src, _texts())
    print(f"spawned driver {h.object_id}: {len(mods)} models x {src}; summary at states_v1/summary_{run_id}.json")
