"""Modal app `aimo-r4-v1`: R4 teacher-forced answer stability on stored traces (prereg-v5 §3; REC-S-063).

**Agent: Siddhant's agent.** Eval HF stack (torch 2.12.1, transformers 5.13.0, `runtime.load_model` bf16), the
same `v5/r4_v5.py` the bundle ships, so train/dev features and eval features share one definition. One GPU
container per model, fanned out by one CPU driver (a detached app keeps only the last triggered function).

  sources: dev   -> /out/cc_v1/dev/<sid>/chunk_*.jsonl.gz (RUN-S-068; Meghna's 60 development problems, K 4)
           train -> /out/oracle_v1/<sid>/{samples.jsonl.gz,traces.npz} (train-main-v2 small rows, k 0..3)
  output:  /out/r4_v1/<sid>/<src>.json  {"cases": {key: {"r4", "deltas", "has_qf", "n_gens"}}, timing}
Generations are cut to the first 4,096 ids (the bundle's E1 cap). Olmo has no dev traces (train only).

  modal run --detach SIDDHANT_WORK/tools/modal_r4.py --run-id RUN-S-0xx
"""
from __future__ import annotations

import gzip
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
DEV_MODELS = ("Qwen/Qwen3.5-4B", "Skywork/Skywork-OR1-Math-7B", "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B")
GPU = "A100-80GB"
TIMEOUT_S = 75 * 60
K_MAX, CAP, BATCH, GROUP = 4, 4096, 8, 8
_ENV = {"HF_HOME": HF_CACHE, "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}

eval_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.12.1", "transformers==5.13.0", "accelerate==1.13.0", "safetensors==0.8.0",
                 "tokenizers==0.22.2", "huggingface-hub==1.22.0", "numpy")
    .env(_ENV)
    .add_local_dir(str(WORK / "v1"), "/root/work/v1", ignore=["__pycache__", "*.pyc"])
    .add_local_file(str(WORK / "v5" / "perturb_v5.py"), "/root/work/v5/perturb_v5.py")
    .add_local_file(str(WORK / "v5" / "r4_v5.py"), "/root/work/v5/r4_v5.py")
    .add_local_file(str(TOOLS / "modal_r4.py"), "/root/work/tools/modal_r4.py")
)
hf_vol = modal.Volume.from_name("aimo-hf-cache")
out_vol = modal.Volume.from_name("aimo-features", create_if_missing=True)
app = modal.App("aimo-r4-v1")


def sid(model_id: str) -> str:
    return model_id.replace("/", "__")


def _read_chunks(paths) -> list[dict]:
    rows = []
    for p in sorted(paths):
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            lines = [json.loads(l) for l in fh if l.strip()]
        rows += lines[1:]  # line 0 is the chunk header
    return rows


def load_items(root: Path, src: str, model_id: str, texts: dict, k_max: int = K_MAX, cap: int = CAP) -> list:
    """[(case key, problem text, [gen ids for k = 0..k_max-1, k-sorted])] for one model and source.
    Works on the Volume (root=/out) and on a local download (root=SIDDHANT_WORK/features)."""
    import numpy as np

    by: dict = {}
    if src == "dev":
        for s in _read_chunks((Path(root) / "cc_v1" / "dev" / sid(model_id)).rglob("chunk_*.jsonl.gz")):
            if int(s["k"]) < k_max:
                by.setdefault(s["cc_id"], []).append((int(s["k"]), list(s["tok_ids"])[:cap]))
        text = lambda key: texts["dev"][key]  # noqa: E731
    elif src == "train":
        d = Path(root) / "oracle_v1" / sid(model_id)
        with gzip.open(d / "samples.jsonl.gz", "rt", encoding="utf-8") as fh:
            recs = [json.loads(l) for l in fh if l.strip()]
        z = np.load(d / "traces.npz")
        tok_ids, off = z["tok_ids"], z["offsets"]
        if len(off) != len(recs) + 1:
            raise RuntimeError(f"{model_id}: {len(recs)} records vs {len(off)} offsets")
        for i, r in enumerate(recs):
            if int(r["k"]) < k_max:
                by.setdefault(str(int(r["row_idx"])), []).append((int(r["k"]), tok_ids[off[i]:off[i + 1]][:cap].tolist()))
        text = lambda key: texts["train"][key]  # noqa: E731
    else:
        raise ValueError(src)
    return [(key, text(key), [g for _, g in sorted(v)]) for key, v in sorted(by.items())]


@app.function(image=eval_image, gpu=GPU, cpu=4, memory=49152, timeout=TIMEOUT_S,
              volumes={HF_CACHE: hf_vol, OUT: out_vol})
def r4(model_id: str, sources: list[str], texts: dict) -> dict:
    import time

    sys.path[:0] = ["/root/work/v1", "/root/work/v5"]
    import runtime as rt
    import r4_v5

    out_dir = Path(OUT) / "r4_v1" / sid(model_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model, tok, info = rt.load_model(model_id, device="cuda")
    log = {"model_id": model_id, "load_s": round(time.time() - t0, 1), "sources": {}}
    for src in sources:
        path = out_dir / f"{src}.json"
        if path.exists():
            log["sources"][src] = "exists"
            continue
        items = load_items(Path(OUT), src, model_id, texts)
        if not items:
            log["sources"][src] = "no items"
            continue
        t1, cases = time.time(), {}
        for g0 in range(0, len(items), GROUP):
            grp = items[g0:g0 + GROUP]
            res = r4_v5.r4_cases(model, tok, [t for _, t, _ in grp], [g for _, _, g in grp], batch_size=BATCH, cap=CAP)
            for (key, _, gens), r in zip(grp, res):
                cases[key] = {**r, "n_gens": len(gens)}
            print(f"[{model_id}] {src} {g0 + len(grp)}/{len(items)} cases, {time.time() - t1:.0f} s", flush=True)
        dt = time.time() - t1
        n_gen = sum(len(g) for _, _, g in items)
        rec = {"model_id": model_id, "src": src, "cap": CAP, "k_max": K_MAX, "n_cases": len(cases), "n_gens": n_gen,
               "s": round(dt, 1), "s_per_gen": round(dt / max(1, n_gen), 2),
               "n_r4": sum(c["r4"] is not None for c in cases.values()), "cases": cases}
        path.write_text(json.dumps(rec))
        out_vol.commit()
        log["sources"][src] = {k: v for k, v in rec.items() if k != "cases"}
        print(f"[{model_id}] {src}: {log['sources'][src]}", flush=True)
    model = tok = None
    rt.free_model(None)
    log["total_s"] = round(time.time() - t0, 1)
    (out_dir / "timing.json").write_text(json.dumps(log, indent=1))
    out_vol.commit()
    return log


@app.function(image=eval_image, cpu=1, memory=2048, timeout=TIMEOUT_S + 15 * 60, volumes={OUT: out_vol})
def driver(run_id: str, plan: list, texts: dict) -> dict:
    results = []
    for (m, srcs), res in zip(plan, r4.starmap([(m, srcs, texts) for m, srcs in plan], return_exceptions=True,
                                                wrap_returned_exceptions=False)):
        if isinstance(res, BaseException):
            res = {"model_id": m, "error": f"{type(res).__name__}: {str(res)[:800]}"}
        results.append(res)
        print(f"[driver] {json.dumps(res, default=str)[:800]}", flush=True)
    path = Path(OUT) / "r4_v1" / f"summary_{run_id}.json"
    path.write_text(json.dumps({"run_id": run_id, "results": results}, indent=1, default=str))
    out_vol.commit()
    return {"run_id": run_id, "results": results}


def texts() -> dict:
    dev = {json.loads(l)["cc_id"]: json.loads(l)["problem"]
           for l in (WORK / "data" / "dev-meghna" / "problems.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    train = {str(i): json.loads(l)["problem"] for i, l in enumerate(
        x for x in (WORK / "data" / "train-main-v2" / "rows_small.jsonl").read_text(encoding="utf-8").splitlines() if x.strip())}
    return {"dev": dev, "train": train}


def plan_for(models) -> list:
    return [(m, (["dev"] if m in DEV_MODELS else []) + ["train"]) for m in models]


def _check_ledger(run_id: str) -> None:
    ledger = WORK / "compute_ledger.jsonl"
    rows = [json.loads(l) for l in ledger.read_text(encoding="utf-8").splitlines() if l.strip()] \
        if ledger.exists() else []
    hit = [r for r in rows if r.get("run_id") == run_id]
    if not hit or hit[-1].get("actual_dollars") is not None:
        raise SystemExit(f"refusing to launch: no open ledger estimate for {run_id}")


@app.local_entrypoint()
def main(run_id: str, models: str = ",".join(MODELS)):
    _check_ledger(run_id)
    plan = plan_for([m for m in models.split(",") if m])
    h = driver.spawn(run_id, plan, texts())
    print(f"spawned driver {h.object_id}: {plan}; summary at r4_v1/summary_{run_id}.json")
