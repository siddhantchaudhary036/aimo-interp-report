"""Modal app `aimo-prefill-v1`: Step B prefill features for the 4 small models (RUN-S-011).

**Agent: Siddhant's agent** (REC-S-006, feeds REC-S-009 arms B1/B2 and the REC-S-007 R12 control).
Small track only: no gpt-oss, no H100.

One `modal run` does everything:
  1. `download` (CPU, .map over the 4 models): snapshot into the `aimo-hf-cache` Volume; skipped
     when the completion marker `/hf-cache/_complete/<safe_id>.json` exists.
  2. `prefill_all` (one L4 container): models smallest first. Each model: load once, 2-item
     canary (finite features, 5 depths) before the full pass, then 172 items (36 train texts,
     36 typo copies, 100 ref100), save `/out/prefill_v1/<safe_id>.npz` + `.json`, commit, free.
     A model whose npz + json already exist is skipped (resume after a crash or preemption).
  The per-model code is `SIDDHANT_WORK/tools/prefill_extract.py`, which imports the shipped
  runtime `SIDDHANT_WORK/v1/runtime.py` (train/eval parity).

Run from the repo root with the global Python that has modal (after a ledger estimate):
  modal run SIDDHANT_WORK/tools/modal_prefill.py --run-id RUN-S-011
Then:
  modal volume get aimo-features /prefill_v1 SIDDHANT_WORK/features/
  .venv\\Scripts\\python.exe SIDDHANT_WORK/tools/prefill_extract.py summarize --dir SIDDHANT_WORK/features/prefill_v1
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import modal

TOOLS = Path(__file__).resolve().parent
WORK = TOOLS.parent
HF_CACHE, OUT = "/hf-cache", "/out"
MODELS = (  # smallest first
    "Qwen/Qwen3.5-4B",
    "Skywork/Skywork-OR1-Math-7B",
    "allenai/Olmo-3-7B-Think",
    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
)
GPU = "L4"

# Same pins as Dockerfile.competition (torch 2.12.1 there is the CUDA 13.2 build).
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.12.1", "transformers==5.13.0", "accelerate==1.13.0", "safetensors==0.8.0",
        "tokenizers==0.22.2", "huggingface-hub==1.22.0", "numpy",
    )
    .env({"HF_HOME": HF_CACHE, "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(str(WORK / "v1"), "/root/work/v1", ignore=["__pycache__", "*.pyc"])
    .add_local_file(str(TOOLS / "prefill_extract.py"), "/root/work/tools/prefill_extract.py")
)
hf_vol = modal.Volume.from_name("aimo-hf-cache", create_if_missing=True)
out_vol = modal.Volume.from_name("aimo-features", create_if_missing=True)
app = modal.App("aimo-prefill-v1")


def _sid(model_id: str) -> str:
    return model_id.replace("/", "__")


@app.function(image=image, cpu=4, memory=8192, timeout=30 * 60, volumes={HF_CACHE: hf_vol})
def download(model_id: str) -> dict:
    import os

    from huggingface_hub import HfApi, snapshot_download

    marker = Path(HF_CACHE) / "_complete" / f"{_sid(model_id)}.json"
    if marker.exists():
        return {"model_id": model_id, "skipped": True, **json.loads(marker.read_text())}
    t0 = time.time()
    files = HfApi().list_repo_files(model_id)
    ignore = ["original/*", "metal/*", "*.gguf", "*.onnx"]
    if any(f.endswith(".safetensors") for f in files):
        ignore += ["*.bin", "*.pth", "*.pt", "*.msgpack", "*.h5"]
    path = snapshot_download(model_id, ignore_patterns=ignore)
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs)
    info = {"model_id": model_id, "path": path, "gib": round(size / 2**30, 2),
            "download_s": round(time.time() - t0, 1)}
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(info))
    hf_vol.commit()
    return {"skipped": False, **info}


@app.function(image=image, gpu=GPU, timeout=25 * 60, volumes={HF_CACHE: hf_vol, OUT: out_vol})
def prefill_all(items: list[dict], models: list[str]) -> list[dict]:
    import os

    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, "/root/work/tools")
    import torch

    import prefill_extract as pe

    x = torch.ones(256, 256, device="cuda")
    assert float((x @ x).sum()) == 256.0 ** 3, "CUDA matmul check failed"
    print(f"torch {torch.__version__} cuda {torch.version.cuda} on {torch.cuda.get_device_name(0)}", flush=True)
    out_dir = Path(OUT) / "prefill_v1"
    metas = []
    for model_id in models:
        sid = _sid(model_id)
        if (out_dir / f"{sid}.npz").exists() and (out_dir / f"{sid}.json").exists():
            print(f"[{model_id}] exists, skipping", flush=True)
            metas.append({"model_id": model_id, "skipped": True})
            continue
        t0 = time.time()
        meta = pe.extract_model(model_id, items, out_dir, batch_size=8, device="cuda")
        out_vol.commit()
        metas.append({**meta, "container_s": round(time.time() - t0, 1)})
    return metas


def _check_ledger(run_id: str) -> None:
    ledger = WORK / "compute_ledger.jsonl"
    rows = [json.loads(l) for l in ledger.read_text(encoding="utf-8").splitlines() if l.strip()] \
        if ledger.exists() else []
    hit = [r for r in rows if r.get("run_id") == run_id]
    if not hit or hit[-1].get("actual_dollars") is not None:
        raise SystemExit(f"refusing to launch: no open ledger estimate for {run_id} "
                         f"(run compute_ledger.py estimate first)")


@app.local_entrypoint()
def main(run_id: str, models: str = ",".join(MODELS), skip_download: bool = False):
    _check_ledger(run_id)
    sys.path.insert(0, str(TOOLS))
    import prefill_extract as pe

    items = pe.build_items(WORK / "data" / "train-main-v2" / "rows.jsonl",
                           WORK / "data" / "external_ref" / "ref100.jsonl")
    model_list = [m for m in models.split(",") if m]
    print(f"{run_id}: {len(items)} items x {len(model_list)} models on {GPU}")
    timing = {"run_id": run_id, "gpu": GPU, "models": model_list, "n_items": len(items)}
    t0 = time.time()
    if not skip_download:
        timing["download"] = list(download.map(model_list))
        print(json.dumps(timing["download"], indent=1))
    t1 = time.time()
    timing["download_wall_s"] = round(t1 - t0, 1)
    timing["prefill"] = prefill_all.remote(items, model_list)
    timing["prefill_wall_s"] = round(time.time() - t1, 1)
    timing["total_wall_s"] = round(time.time() - t0, 1)
    out = WORK / "data" / "modal" / run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "timing.json").write_text(json.dumps(timing, indent=2, default=str), encoding="utf-8")
    print(f"download {timing['download_wall_s']} s, prefill {timing['prefill_wall_s']} s; wrote {out / 'timing.json'}")
    print("next: modal volume get aimo-features /prefill_v1 SIDDHANT_WORK/features/")
