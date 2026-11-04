"""Modal app `aimo-oracle-v1`: Step C oracle sampling + HF throughput for the 4 small models.

**Agent: Siddhant's agent** (REC-S-023 oracle, REC-S-021 throughput; Small track only: no
gpt-oss, no H100). One `modal run` does, in order:
  1. smoke: `oracle` on Qwen/Qwen3.5-4B x 2 rows, K=2, rounds 128+128 (fresh, own folder). The
     full run starts only if it returns 4 samples.
  2. `hf_timing` (eval image = Dockerfile.competition pins) spawned in one container: per model
     `runtime.load_model` + `runtime.sample_capped` at (batch, cap) = (8, 1024), (32, 4096),
     (64, 2048), each under a 90 s deadline -> tokens/s of the bundle's own code.
  3. `oracle` per model in parallel containers (vLLM 0.31.0): 37 rows x K=8 at the label decoding,
     rounds to 32k new tokens, forced answers at 2k/4k/8k/16k and at the end, each container
     bounded by a generation budget (BUDGET_S). Resumable: round state in
     /out/oracle_v1_state/<sid>/, outputs in /out/oracle_v1/<sid>/ (timing.json = done marker).
GPU: A100-80GB for both phases. It has 2.3x the memory bandwidth and 1.7x the KV memory of
L40S for 1.28x the price (Olmo-3-7B has 32 KV heads, ~0.5 MB KV per token), and its bandwidth
(2.0 TB/s) is close to the eval RTX PRO 6000 (1.8 TB/s), so the HF tokens/s transfer.
vLLM 0.31.0 (released 2026-10-05; README lists Qwen3.5 hybrid support) pins torch 2.13.0 and
transformers <5.18, so it runs in its own image with transformers 5.13.0; HF timing uses the
eval pins (torch 2.12.1, transformers 5.13.0).

Run from the repo root with the global Python that has modal (after a ledger estimate):
  modal run SIDDHANT_WORK/tools/modal_oracle.py --run-id RUN-S-012
Then:
  modal volume get aimo-features /oracle_v1 SIDDHANT_WORK/features/
  .venv\\Scripts\\python.exe SIDDHANT_WORK/tools/build_oracle_features.py --dir SIDDHANT_WORK/features/oracle_v1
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
MODELS = (
    "Qwen/Qwen3.5-4B",
    "Skywork/Skywork-OR1-Math-7B",
    "allenai/Olmo-3-7B-Think",
    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
)
GPU = "A100-80GB"
VLLM_VERSION = "0.31.0"
# Generation wall-clock budget per model (s). The run stops extending traces once the next round
# would pass it; unfinished samples then get forced answers. Sized from the KV/bandwidth estimate
# (rows x 8 samples, ~16k mean tokens): Qwen 112 seqs, Skywork 24, Olmo 80 (KV-bound), DeepSeek 80.
BUDGET_S = {
    "Qwen/Qwen3.5-4B": 1200,
    "Skywork/Skywork-OR1-Math-7B": 600,
    "allenai/Olmo-3-7B-Think": 1500,
    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B": 1320,
}
HF_CONFIGS = ((8, 1024), (32, 4096), (64, 2048))
HF_DEADLINE_S = 90.0

_ENV = {"HF_HOME": HF_CACHE, "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}
vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(f"vllm=={VLLM_VERSION}", "transformers==5.13.0", "numpy")
    .env({**_ENV, "VLLM_USE_FLASHINFER_SAMPLER": "0"})
    .add_local_dir(str(WORK / "v1"), "/root/work/v1", ignore=["__pycache__", "*.pyc"])
    .add_local_file(str(TOOLS / "oracle_core.py"), "/root/work/tools/oracle_core.py")
)
# Same pins as Dockerfile.competition (the eval stack the bundle runs on).
eval_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.12.1", "transformers==5.13.0", "accelerate==1.13.0", "safetensors==0.8.0",
        "tokenizers==0.22.2", "huggingface-hub==1.22.0", "numpy",
    )
    .env(_ENV)
    .add_local_dir(str(WORK / "v1"), "/root/work/v1", ignore=["__pycache__", "*.pyc"])
    .add_local_file(str(TOOLS / "oracle_core.py"), "/root/work/tools/oracle_core.py")
)
hf_vol = modal.Volume.from_name("aimo-hf-cache")
out_vol = modal.Volume.from_name("aimo-features", create_if_missing=True)
app = modal.App("aimo-oracle-v1")


def _sid(model_id: str) -> str:
    return model_id.replace("/", "__")


@app.function(image=vllm_image, gpu=GPU, cpu=8, memory=32768, timeout=50 * 60,
              volumes={HF_CACHE: hf_vol, OUT: out_vol})
def oracle(model_id: str, rows: list[dict], smoke: bool = False) -> dict:
    sys.path.insert(0, "/root/work/tools")
    import oracle_core as oc

    sid = _sid(model_id)
    if smoke:
        return oc.run_oracle(model_id, rows, Path(OUT) / "oracle_smoke" / sid, Path(OUT) / "oracle_smoke_state" / sid,
                             K=2, rounds=(128, 128), trunc_caps=(128,), budget_s=300, commit=out_vol.commit,
                             fresh=True)
    return oc.run_oracle(model_id, rows, Path(OUT) / "oracle_v1" / sid, Path(OUT) / "oracle_v1_state" / sid,
                         K=oc.K_DEFAULT, budget_s=BUDGET_S[model_id], commit=out_vol.commit)


@app.function(image=eval_image, gpu=GPU, cpu=4, memory=32768, timeout=35 * 60,
              volumes={HF_CACHE: hf_vol, OUT: out_vol})
def hf_timing(problems_by_model: dict) -> list[dict]:
    import torch

    sys.path.insert(0, "/root/work/tools")
    import oracle_core as oc

    print(f"torch {torch.__version__} cuda {torch.version.cuda} on {torch.cuda.get_device_name(0)}", flush=True)
    path = Path(OUT) / "oracle_v1" / "hf_timing.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = json.loads(path.read_text()) if path.exists() else []
    have = {d["model_id"] for d in done if "error" not in d}
    results = [d for d in done if d["model_id"] in have]
    for model_id, problems in problems_by_model.items():
        if model_id in have:
            continue
        try:
            res = oc.hf_timing_model(model_id, problems, HF_CONFIGS, deadline_s=HF_DEADLINE_S)
        except Exception as exc:  # noqa: BLE001 - one model failing must not lose the others
            res = {"model_id": model_id, "error": f"{type(exc).__name__}: {str(exc)[:500]}"}
            print(f"[{model_id}] HF timing failed: {res['error']}", flush=True)
        results.append(res)
        path.write_text(json.dumps(results, indent=1, default=str))
        out_vol.commit()
    return results


def _check_ledger(run_id: str) -> None:
    ledger = WORK / "compute_ledger.jsonl"
    rows = [json.loads(l) for l in ledger.read_text(encoding="utf-8").splitlines() if l.strip()] \
        if ledger.exists() else []
    hit = [r for r in rows if r.get("run_id") == run_id]
    if not hit or hit[-1].get("actual_dollars") is not None:
        raise SystemExit(f"refusing to launch: no open ledger estimate for {run_id} "
                         f"(run compute_ledger.py estimate first)")


@app.local_entrypoint()
def main(run_id: str, models: str = ",".join(MODELS), skip_smoke: bool = False, skip_hf: bool = False):
    _check_ledger(run_id)
    src = WORK / "data" / "train-main-v2" / "rows_small.jsonl"
    rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    for i, r in enumerate(rows):
        r["row_idx"] = i  # file order of rows_small.jsonl
    model_list = [m for m in models.split(",") if m]
    by_model = {m: [{k: r[k] for k in ("row_idx", "problem", "problem_hash", "family_id")}
                    for r in rows if r["model_id"] == m] for m in model_list}
    print(f"{run_id}: {sum(len(v) for v in by_model.values())} rows over {len(model_list)} models on {GPU}; "
          f"vLLM {VLLM_VERSION}; budgets {BUDGET_S}")
    out = WORK / "data" / "modal" / run_id
    out.mkdir(parents=True, exist_ok=True)
    timing = {"run_id": run_id, "gpu": GPU, "vllm": VLLM_VERSION, "models": model_list,
              "rows_per_model": {m: len(v) for m, v in by_model.items()}, "budget_s": BUDGET_S}
    t0 = time.time()

    if not skip_smoke:
        m0 = model_list[0]
        smoke = oracle.remote(m0, by_model[m0][:2], smoke=True)
        timing["smoke"] = smoke
        timing["smoke_wall_s"] = round(time.time() - t0, 1)
        print(f"smoke {m0}: engine {smoke.get('engine')} samples {smoke.get('n_samples')} "
              f"in {timing['smoke_wall_s']} s; errors {smoke.get('engine_errors')}")
        # vLLM path: 2 rows x K=2. HF fallback path (vLLM could not load the model): 2 rows x K=4.
        if smoke.get("n_samples") != (8 if smoke.get("engine") == "hf_fallback" else 4):
            (out / "timing.json").write_text(json.dumps(timing, indent=2, default=str), encoding="utf-8")
            raise SystemExit("smoke failed: expected 4 samples; not launching the full run")

    t1 = time.time()
    hf_call = None if skip_hf else hf_timing.spawn({m: [r["problem"] for r in by_model[m][:2]] for m in model_list})
    timing["oracle"] = []
    for m, res in zip(model_list, oracle.starmap([(m, by_model[m], False) for m in model_list],
                                                 return_exceptions=True)):
        if isinstance(res, BaseException):
            res = {"model_id": m, "error": f"{type(res).__name__}: {str(res)[:500]}"}
        timing["oracle"].append(res)
        print(f"oracle {m}: " + json.dumps({k: res.get(k) for k in (
            "engine", "K", "gen_s", "total_s", "new_tokens", "tok_s_overall", "tokens_mean",
            "finished_frac", "none_frac_full", "budget_hit", "error")}))
    timing["oracle_wall_s"] = round(time.time() - t1, 1)
    if hf_call is not None:
        try:
            timing["hf_timing"] = hf_call.get()
        except Exception as exc:  # noqa: BLE001
            timing["hf_timing"] = {"error": f"{type(exc).__name__}: {str(exc)[:500]}"}
    timing["total_wall_s"] = round(time.time() - t0, 1)
    (out / "timing.json").write_text(json.dumps(timing, indent=2, default=str), encoding="utf-8")
    print(f"total {timing['total_wall_s']} s; wrote {out / 'timing.json'}")
    print("next: modal volume get aimo-features /oracle_v1 SIDDHANT_WORK/features/")
