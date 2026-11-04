"""Modal app `aimo-lab-v1`: self-labelled lab sampling for the 4 small models (prereg-sub2 §2).

**Agent: Siddhant's agent** (REC-S-015; workflow wf_bcbbc4157bedbf64). Small track only: no gpt-oss,
no H100. One `modal run` per wave:
  w1: plumbing smoke (Qwen x 2 items, K 2, 128 tokens; the full run is refused unless it returns
      4 samples), then one A100-80GB container per model in parallel (vLLM 0.31.0, label decoding),
      generation budgets BUDGET_S (prereg §2.4).
  w2: the next N2 lab problems (same containers) plus the B1- prefill for ALL lab problems in one
      L4 container on the eval image (`runtime.prefill_features`, RUN-S-011 code).
Outputs on the `aimo-features` Volume: /lab_v1/<sid>/<wave>/{chunk_NN.jsonl.gz,timing.json} and
/lab_v1/prefill/<sid>.json. Resumable: existing chunks are skipped.

Run from the repo root (after a ledger estimate):
  modal run SIDDHANT_WORK/tools/modal_lab.py --run-id RUN-S-039 --wave w1 --lab-ids L001,L002,L003,L004,L005
Then:
  modal volume get --force aimo-features /lab_v1 SIDDHANT_WORK/features/
  .venv\\Scripts\\python.exe SIDDHANT_WORK/tools/build_lab_features.py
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
# prereg-sub2 §2.4 generation budgets (s); container timeout = 1.5 x the largest budget + 10 min.
BUDGET_S = {
    "Qwen/Qwen3.5-4B": 360,
    "Skywork/Skywork-OR1-Math-7B": 300,
    "allenai/Olmo-3-7B-Think": 1260,
    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B": 600,
}
# Problems per llm.generate call (<= 5). Smaller chunks for the slow models so the budget check
# between chunks can stop them before the container timeout.
CHUNK = {
    "Qwen/Qwen3.5-4B": 5,
    "Skywork/Skywork-OR1-Math-7B": 5,
    "allenai/Olmo-3-7B-Think": 2,
    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B": 2,
}
LAB_TIMEOUT_S = int(1.5 * max(BUDGET_S.values()) + 600)

_ENV = {"HF_HOME": HF_CACHE, "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}


def _add_code(img):
    return (img.add_local_dir(str(WORK / "v1"), "/root/work/v1", ignore=["__pycache__", "*.pyc"])
            .add_local_file(str(WORK / "v2" / "features_v2.py"), "/root/work/v2/features_v2.py")
            .add_local_file(str(TOOLS / "oracle_core.py"), "/root/work/tools/oracle_core.py")
            .add_local_file(str(TOOLS / "lab_core.py"), "/root/work/tools/lab_core.py"))


vllm_image = _add_code(
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(f"vllm=={VLLM_VERSION}", "transformers==5.13.0", "numpy")
    .env({**_ENV, "VLLM_USE_FLASHINFER_SAMPLER": "0"})
)
eval_image = _add_code(
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.12.1", "transformers==5.13.0", "accelerate==1.13.0", "safetensors==0.8.0",
        "tokenizers==0.22.2", "huggingface-hub==1.22.0", "numpy",
    )
    .env(_ENV)
)
hf_vol = modal.Volume.from_name("aimo-hf-cache")
out_vol = modal.Volume.from_name("aimo-features", create_if_missing=True)
app = modal.App("aimo-lab-v1")


def _sid(model_id: str) -> str:
    return model_id.replace("/", "__")


@app.function(image=vllm_image, gpu=GPU, cpu=8, memory=32768, timeout=LAB_TIMEOUT_S,
              volumes={HF_CACHE: hf_vol, OUT: out_vol})
def lab(model_id: str, problems: list[dict], wave: str, smoke: bool = False) -> dict:
    sys.path.insert(0, "/root/work/tools")
    import lab_core as lc

    sid = _sid(model_id)
    if smoke:
        return lc.run_lab(model_id, problems, Path(OUT) / "lab_smoke" / sid, budget_s=300, commit=out_vol.commit,
                          chunk_size=5, k_label=2, k_feat=0, max_label=128, max_feat=128, fresh=True) | {
            "conditions_per_problem": 3}
    return lc.run_lab(model_id, problems, Path(OUT) / "lab_v1" / sid / wave, budget_s=BUDGET_S[model_id],
                      commit=out_vol.commit, chunk_size=CHUNK[model_id])


@app.function(image=eval_image, gpu="L4", cpu=4, memory=32768, timeout=25 * 60,
              volumes={HF_CACHE: hf_vol, OUT: out_vol})
def prefill(problems: list[dict]) -> dict:
    sys.path.insert(0, "/root/work/tools")
    import lab_core as lc

    return lc.prefill_lab(list(MODELS), problems, Path(OUT) / "lab_v1" / "prefill", commit=out_vol.commit)


def _check_ledger(run_id: str) -> None:
    ledger = WORK / "compute_ledger.jsonl"
    rows = [json.loads(l) for l in ledger.read_text(encoding="utf-8").splitlines() if l.strip()] \
        if ledger.exists() else []
    hit = [r for r in rows if r.get("run_id") == run_id]
    if not hit or hit[-1].get("actual_dollars") is not None:
        raise SystemExit(f"refusing to launch: no open ledger estimate for {run_id} "
                         f"(run compute_ledger.py estimate first)")


def _check_a1() -> None:
    text = (WORK / "preregistration-sub2.md").read_text(encoding="utf-8")
    if "Amendment A1" not in text.split("## Amendments", 1)[-1]:
        raise SystemExit("refusing to launch: prereg-sub2 amendment A1 (pins) is missing")


@app.local_entrypoint()
def main(run_id: str, wave: str, lab_ids: str, models: str = ",".join(MODELS), skip_smoke: bool = False,
         prefill_all: bool = True):
    _check_ledger(run_id)
    _check_a1()
    pool = [json.loads(l) for l in (WORK / "data" / "lab-v1" / "problems.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()]
    by_id = {p["lab_id"]: p for p in pool}
    ids = [i for i in lab_ids.split(",") if i]
    probs = [{k: by_id[i][k] for k in ("lab_id", "gold", "original", "D", "R")} for i in ids]
    model_list = [m for m in models.split(",") if m]
    out = WORK / "data" / "modal" / run_id
    out.mkdir(parents=True, exist_ok=True)
    timing = {"run_id": run_id, "wave": wave, "gpu": GPU, "vllm": VLLM_VERSION, "lab_ids": ids, "models": model_list,
              "budget_s": BUDGET_S, "chunk": CHUNK, "lab_timeout_s": LAB_TIMEOUT_S}
    print(f"{run_id} {wave}: {len(ids)} problems x {len(model_list)} models on {GPU}; budgets {BUDGET_S}")
    t0 = time.time()
    if wave == "w1" and not skip_smoke:
        sm = lab.remote(MODELS[0], probs[:2], wave, smoke=True)
        n = sum(c["n_requests"] for c in sm.get("chunks", []))
        timing["smoke"] = {k: sm.get(k) for k in ("gen_s", "total_s", "new_tokens", "canary", "engine_errors")}
        timing["smoke"]["n_samples_orig"] = n // 3
        timing["smoke_wall_s"] = round(time.time() - t0, 1)
        print(f"smoke: {n} requests ({n // 3} on orig) in {timing['smoke_wall_s']} s; canary {sm.get('canary')}")
        if n // 3 != 4:
            (out / "timing.json").write_text(json.dumps(timing, indent=2, default=str), encoding="utf-8")
            raise SystemExit("smoke failed: expected 4 orig samples; not launching the full run")
    t1 = time.time()
    pf = None
    if wave == "w2" and prefill_all:
        upto = max(int(i[1:]) for i in ids)
        pf = prefill.spawn([{k: p[k] for k in ("lab_id", "original")} for p in pool if int(p["lab_id"][1:]) <= upto])
    timing["lab"] = []
    for m, res in zip(model_list, lab.starmap([(m, probs, wave, False) for m in model_list], return_exceptions=True)):
        if isinstance(res, BaseException):
            res = {"model_id": m, "error": f"{type(res).__name__}: {str(res)[:500]}"}
        timing["lab"].append(res)
        print(f"lab {m}: " + json.dumps({k: res.get(k) for k in (
            "gen_s", "total_s", "new_tokens", "tok_s_overall", "label_trunc_frac", "label_none_frac",
            "lab_ids_missing", "budget_hit", "pilot_sanity_ok", "error")}))
    timing["lab_wall_s"] = round(time.time() - t1, 1)
    if pf is not None:
        try:
            timing["prefill"] = pf.get()
        except Exception as exc:  # noqa: BLE001
            timing["prefill"] = {"error": f"{type(exc).__name__}: {str(exc)[:500]}"}
        print(f"prefill: {timing['prefill']}")
    timing["total_wall_s"] = round(time.time() - t0, 1)
    (out / "timing.json").write_text(json.dumps(timing, indent=2, default=str), encoding="utf-8")
    print(f"total {timing['total_wall_s']} s; wrote {out / 'timing.json'}")
    print("next: modal volume get --force aimo-features /lab_v1 SIDDHANT_WORK/features/")
