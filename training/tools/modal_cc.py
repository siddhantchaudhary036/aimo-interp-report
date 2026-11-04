"""Modal app `aimo-cc-v1`: correctness corpus for the small-v4 probe (plan Phase 1; REC-S-059).

**Agent: Siddhant's agent.** Small track only. K 4 samples per (model, problem) of the cc-v1 pool
(`SIDDHANT_WORK/data/cc-v1/problems.jsonl`) at the label decoding, 16,384-token cap, forced answers at
1k/2k/4k/16k (`cc_core.run_cc`). One A100-80GB container per (model, shard), all spawned at once, so the
local client can disconnect (`modal run --detach`, lesson 2026-10-11). Each container writes chunks to the
`aimo-features` Volume and commits after every chunk; reruns skip finished chunks. The launch plan
(smoke problems, shards, budgets) lives in `cc_core` so it is unit tested without the modal package.

Phases (one launch each, after a ledger estimate):
  smoke: the first SMOKE_N problems (stratified) x 4 models, one container each -> /cc_v1/smoke/<sid>/
  full : the remaining problems, sharded per cc_core.SHARDS -> /cc_v1/full/<sid>/shard_<i>/

  modal run --detach SIDDHANT_WORK/tools/modal_cc.py --run-id RUN-S-060 --phase smoke
  modal app list ; modal app logs <app-id>
  modal volume get --force aimo-features /cc_v1 SIDDHANT_WORK/features/
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

TOOLS = Path(__file__).resolve().parent
WORK = TOOLS.parent
for _p in (str(TOOLS), "/root/work/tools"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import cc_core  # noqa: E402

HF_CACHE, OUT = "/hf-cache", "/out"
GPU = "A100-80GB"
VLLM_VERSION = "0.31.0"
TIMEOUT_S = 110 * 60        # ~1.5x the 75-min generation budget, incl. engine start

_ENV = {"HF_HOME": HF_CACHE, "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
        "VLLM_USE_FLASHINFER_SAMPLER": "0"}

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(f"vllm=={VLLM_VERSION}", "transformers==5.13.0", "numpy")
    .env(_ENV)
    .add_local_dir(str(WORK / "v1"), "/root/work/v1", ignore=["__pycache__", "*.pyc"])
    .add_local_file(str(WORK / "v2" / "features_v2.py"), "/root/work/v2/features_v2.py")
    .add_local_file(str(TOOLS / "oracle_core.py"), "/root/work/tools/oracle_core.py")
    .add_local_file(str(TOOLS / "lab_core.py"), "/root/work/tools/lab_core.py")
    .add_local_file(str(TOOLS / "cc_core.py"), "/root/work/tools/cc_core.py")
)
hf_vol = modal.Volume.from_name("aimo-hf-cache")
out_vol = modal.Volume.from_name("aimo-features", create_if_missing=True)
app = modal.App("aimo-cc-v1")


@app.function(image=vllm_image, cpu=1, memory=2048, timeout=TIMEOUT_S + 15 * 60, volumes={OUT: out_vol})
def driver(run_id: str, phase: str, calls: list) -> dict:
    """Remote fan-out (CPU only): runs every (model, shard) container and writes a summary to the Volume.
    The local entrypoint triggers only this function, because a detached app keeps just the last
    triggered function alive after the client disconnects (Modal CLI note, 2026-10-12)."""
    import time

    t0 = time.time()
    results = []
    for c, res in zip(calls, cc.starmap([tuple(c) for c in calls], return_exceptions=True,
                                        wrap_returned_exceptions=False)):
        if isinstance(res, BaseException):
            res = {"model_id": c[0], "subdir": c[2], "error": f"{type(res).__name__}: {str(res)[:800]}"}
        else:
            res = {k: res.get(k) for k in ("model_id", "gen_s", "total_s", "new_tokens", "tok_s_overall",
                                           "tokens_per_sample", "trunc_frac", "acc_final", "budget_hit",
                                           "cc_ids_missing", "skipped")} | {"subdir": c[2]}
        results.append(res)
        print(f"[driver] {json.dumps(res, default=str)[:600]}", flush=True)
    summary = {"run_id": run_id, "phase": phase, "wall_s": round(time.time() - t0, 1), "results": results}
    path = Path(OUT) / "cc_v1" / f"{phase}_summary_{run_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=1, default=str))
    out_vol.commit()
    return summary


@app.function(image=vllm_image, gpu=GPU, cpu=8, memory=32768, timeout=TIMEOUT_S,
              volumes={HF_CACHE: hf_vol, OUT: out_vol})
def cc(model_id: str, problems: list[dict], subdir: str, budget_s: int, cap: int = cc_core.CAP) -> dict:
    try:
        return cc_core.run_cc(model_id, problems, Path(OUT) / "cc_v1" / subdir, budget_s=budget_s,
                              commit=out_vol.commit, cap=int(cap))
    except Exception as exc:  # noqa: BLE001 - leave a visible error marker on the Volume
        err = Path(OUT) / "cc_v1" / subdir / "error.json"
        err.parent.mkdir(parents=True, exist_ok=True)
        err.write_text(json.dumps({"model_id": model_id, "error": f"{type(exc).__name__}: {str(exc)[:2000]}"}))
        out_vol.commit()
        raise


def _check_ledger(run_id: str) -> None:
    ledger = WORK / "compute_ledger.jsonl"
    rows = [json.loads(l) for l in ledger.read_text(encoding="utf-8").splitlines() if l.strip()] \
        if ledger.exists() else []
    hit = [r for r in rows if r.get("run_id") == run_id]
    if not hit or hit[-1].get("actual_dollars") is not None:
        raise SystemExit(f"refusing to launch: no open ledger estimate for {run_id} "
                         f"(run compute_ledger.py estimate first)")


@app.local_entrypoint()
def main(run_id: str, phase: str = "smoke", models: str = ",".join(cc_core.MODELS), dry_run: bool = False):
    if phase not in ("smoke", "full", "heldout", "dev"):
        raise SystemExit("phase must be smoke, full, heldout or dev")
    calls = cc_core.plan_calls(phase, [m for m in models.split(",") if m])
    for m, probs, sub, b, cap in calls:
        print(f"{run_id} {phase}: {m} -> /cc_v1/{sub}: {len(probs)} problems x K {cc_core.K}, cap {cap}, budget {b} s")
    if dry_run:
        return
    _check_ledger(run_id)
    handle = driver.spawn(run_id, phase, [list(c) for c in calls])
    out = WORK / "data" / "modal" / run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "spawned.json").write_text(json.dumps(
        {"run_id": run_id, "phase": phase, "gpu": GPU, "driver_call_id": handle.object_id, "calls": [
            {"model_id": c[0], "subdir": c[2], "n_problems": len(c[1]), "budget_s": c[3]} for c in calls]},
        indent=1), encoding="utf-8")
    print(f"spawned driver {handle.object_id} for {len(calls)} containers; poll `modal app list` and "
          f"`modal volume ls aimo-features cc_v1/{phase}`; summary at cc_v1/{phase}_summary_{run_id}.json")
