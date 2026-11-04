"""Modal app `aimo-states-v2` (G1b, report): target-model residual states along the stored K4 x 4,096 traces.
**Agent: Siddhant's agent** (2026-11-03). Eval HF stack, tools/trace_states.extract unchanged, with positions
(0, 1024, 2048, 4096 generated tokens) and depths (0.25, 0.50, 0.75). One L4 container per model, one spawned
CPU driver. Inputs: /out/cc_v1/{heldout,dev}/<sid>/chunk_*.jsonl.gz (k < 4). Outputs:
/out/states_v2/<sid>/{heldout,dev}.npz with states [n, 4, 3, H] fp16, valid, ids, k.

  $env:PYTHONIOENCODING='utf-8'; modal run --detach SIDDHANT_WORK/writeup/gpu/modal_states2.py --run-id RUN-S-080
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

GPU_DIR = Path(__file__).resolve().parent
WORK = GPU_DIR.parent.parent
TOOLS = WORK / "tools"
HF_CACHE, OUT = "/hf-cache", "/out"
MODELS = ("Qwen/Qwen3.5-4B", "Skywork/Skywork-OR1-Math-7B", "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B")
PHASES = ("heldout", "dev")
POSITIONS = (0, 1024, 2048, 4096)
DEPTHS = (0.25, 0.50, 0.75)
TIMEOUT_S = 75 * 60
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
app = modal.App("aimo-states-v2")


def _sid(m: str) -> str:
    return m.replace("/", "__")


@app.function(image=eval_image, gpu=["L4", "A10G", "L40S"], cpu=4, memory=32768, timeout=TIMEOUT_S,
              volumes={HF_CACHE: hf_vol, OUT: out_vol})
def states(model_id: str, texts: dict) -> dict:
    import gzip
    import time

    import numpy as np
    import torch

    sys.path[:0] = ["/root/work/v1", "/root/work/tools"]
    import runtime as rt
    import trace_states as ts

    out_dir = Path(OUT) / "states_v2" / _sid(model_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model, tok, info = rt.load_model(model_id, device="cuda")
    log = {"model_id": model_id, "load_s": round(time.time() - t0, 1), "phases": {}}
    for phase in PHASES:
        path = out_dir / f"{phase}.npz"
        if path.exists():
            log["phases"][phase] = "exists"
            continue
        items = []
        for f in sorted((Path(OUT) / "cc_v1" / phase / _sid(model_id)).rglob("chunk_*.jsonl.gz")):
            with gzip.open(f, "rt", encoding="utf-8") as fh:
                for s in [json.loads(x) for x in fh if x.strip()][1:]:
                    if int(s["k"]) < 4:
                        p = rt.encode_prompt(tok, rt.build_prompt(tok, texts[phase][s["cc_id"]]))
                        items.append((s["cc_id"], int(s["k"]), p, list(s["tok_ids"])))
        t1 = time.time()
        bs = 4
        while True:
            try:
                res = ts.extract(model, [(p, g) for _, _, p, g in items], depths=DEPTHS, positions=POSITIONS,
                                 batch_size=bs, pad_id=tok.pad_token_id or 0)
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if bs == 1:
                    raise
                bs = max(1, bs // 2)
        np.savez_compressed(path, states=res["states"], valid=res["valid"], ids=np.array([i[0] for i in items]),
                            k=np.array([i[1] for i in items], dtype=np.int32), layers=np.array(res["layers"]),
                            positions=np.array(res["positions"]), depths=np.array(res["depths"]))
        out_vol.commit()
        n_tok = sum(len(p) + min(len(g), max(POSITIONS)) for _, _, p, g in items)
        dt = time.time() - t1
        log["phases"][phase] = {"n": len(items), "s": round(dt, 1), "tok_s": round(n_tok / dt, 1), "batch": bs,
                                "shape": list(res["states"].shape)}
        print(f"[{model_id}] {phase}: {log['phases'][phase]}", flush=True)
    rt.free_model(None)
    log["total_s"] = round(time.time() - t0, 1)
    (out_dir / "timing.json").write_text(json.dumps(log, indent=1)); out_vol.commit()
    return log


@app.function(image=eval_image, cpu=1, memory=2048, timeout=TIMEOUT_S + 15 * 60, volumes={OUT: out_vol})
def driver(run_id: str, texts: dict) -> dict:
    results = []
    for m, r in zip(MODELS, states.starmap([(m, texts) for m in MODELS], return_exceptions=True,
                                             wrap_returned_exceptions=False)):
        if isinstance(r, BaseException):
            r = {"model_id": m, "error": f"{type(r).__name__}: {str(r)[:800]}"}
        results.append(r)
        print(f"[driver] {json.dumps(r, default=str)[:800]}", flush=True)
    p = Path(OUT) / "states_v2" / f"summary_{run_id}.json"
    p.write_text(json.dumps({"run_id": run_id, "results": results}, indent=1, default=str)); out_vol.commit()
    return {"run_id": run_id}


def _texts() -> dict:
    def load(p, key="cc_id"):
        return {json.loads(l)[key]: json.loads(l)["problem"] for l in p.read_text(encoding="utf-8").splitlines() if l.strip()}
    return {"heldout": load(WORK / "data" / "heldout-meghna" / "problems.jsonl"),
            "dev": load(WORK / "data" / "dev-meghna" / "problems.jsonl")}


def _check_ledger(run_id: str) -> None:
    rows = [json.loads(l) for l in (WORK / "compute_ledger.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    hit = [r for r in rows if r.get("run_id") == run_id]
    if not hit or hit[-1].get("actual_dollars") is not None:
        raise SystemExit(f"refusing to launch: no open ledger estimate for {run_id}")


@app.local_entrypoint()
def main(run_id: str):
    _check_ledger(run_id)
    h = driver.spawn(run_id, _texts())
    print(f"spawned states2 driver {h.object_id}")
