"""Modal app `aimo-preflight-v1`: GPU preflight of an exact Submission zip on the 37 small train cases.

**Agent: Siddhant's agent** (REC-S-022 bundle, REC-S-021 throughput, REC-S-043 invariance).
One `modal run`, one L40S container (a conservative stand-in for the eval RTX PRO 6000: about half
its memory bandwidth and VRAM). Inside it, offline (HF_HUB_OFFLINE=1, weights from the
`aimo-hf-cache` Volume), on the eval package pins:
  1. extract the zip, check `small.txt` at its root, hash it;
  2. run the upstream `ingestion.py --track small` on the 37 small train cases (34 labeled + 3 null);
  3. check every prediction is valid; score the 34 labeled ones with upstream `scoring.py`
     (the 3 null rows are dropped first, as val/test exclude them);
  4. batch invariance (`preflight_invariance.py`): seeded shuffled batch + 1 alone call per model;
  5. collect the bundle's `AIMO_LOG` lines (device, timings, tokens/s, VRAM, fallback path).
Image difference vs Dockerfile.competition: debian_slim + PyPI `torch==2.12.1` wheel (its CUDA
build is recorded at run time) instead of the `pytorch/pytorch:2.12.1-cuda13.2` base image; the
other pins are identical.

Run from the repo root with the global Python that has modal (after a ledger estimate):
  python -m modal run SIDDHANT_WORK/tools/modal_preflight.py --run-id RUN-S-030 --zip SIDDHANT_WORK/dist/small-v1-small.zip
small-v2 (sampling bundle): `--gpu A100-80GB --alone 1 --alone-models <ids> --shuffled-models <ids>`
restricts the invariance re-runs to the listed models (comma-separated; empty = all).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import modal

TOOLS = Path(__file__).resolve().parent
WORK = TOOLS.parent
REPO = WORK.parent
HF_CACHE, OUT = "/hf-cache", "/out"
GPU = "L40S"
ZIP_IN_IMAGE = "/root/pre/submission.zip"
DEFAULT_ZIP = WORK / "dist" / "small-v1-small.zip"
CASES = WORK / "data" / "train-main-v2" / "cases_small"

_ENV = {"HF_HOME": HF_CACHE, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false"}
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.12.1", "transformers==5.13.0", "accelerate==1.13.0", "safetensors==0.8.0",
        "tokenizers==0.22.2", "huggingface-hub==1.22.0", "scikit-learn==1.8.0", "joblib==1.5.3",
        "pandas==3.0.3", "numpy",
    )
    .env(_ENV)
    .add_local_dir(str(REPO / "components" / "ingestion_program"), "/root/components/ingestion_program",
                   ignore=["__pycache__", "*.pyc"])
    .add_local_dir(str(REPO / "components" / "scoring_program"), "/root/components/scoring_program",
                   ignore=["__pycache__", "*.pyc"])
    .add_local_dir(str(CASES), "/root/pre/cases")
    .add_local_file(str(TOOLS / "preflight_invariance.py"), "/root/pre/preflight_invariance.py")
)
hf_vol = modal.Volume.from_name("aimo-hf-cache")
out_vol = modal.Volume.from_name("aimo-features", create_if_missing=True)
app = modal.App("aimo-preflight-v1")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@app.function(image=image, gpu=GPU, cpu=4, memory=32768, timeout=30 * 60,
              volumes={HF_CACHE: hf_vol, OUT: out_vol})
def preflight(run_id: str, zip_bytes: bytes, expected_sha: str, alone: int = 1,
              alone_models: str = "", shuffled_models: str = "") -> dict:
    return _preflight(run_id, zip_bytes, expected_sha, GPU, alone, alone_models, shuffled_models)


@app.function(image=image, gpu="A100-80GB", cpu=4, memory=32768, timeout=35 * 60,
              volumes={HF_CACHE: hf_vol, OUT: out_vol})
def preflight_a100(run_id: str, zip_bytes: bytes, expected_sha: str, alone: int = 1,
                   alone_models: str = "", shuffled_models: str = "") -> dict:
    """small-v2: A100-80GB is closest to the eval RTX PRO 6000's bandwidth and cheapest per token."""
    return _preflight(run_id, zip_bytes, expected_sha, "A100-80GB", alone, alone_models, shuffled_models)


GPU_FUNCTIONS = {"L40S": preflight, "A100-80GB": preflight_a100}


def _preflight(run_id: str, zip_bytes: bytes, expected_sha: str, gpu: str, alone: int,
               alone_models: str, shuffled_models: str) -> dict:
    import os
    import shutil
    import subprocess
    import sys
    import zipfile

    t_start = time.time()
    rep: dict = {"run_id": run_id, "gpu_requested": gpu, "alone": alone, "alone_models": alone_models,
                 "shuffled_models": shuffled_models}
    work = Path("/tmp/pre")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    zpath = work / "submission.zip"
    zpath.write_bytes(zip_bytes)
    rep["zip_sha256"] = _sha(zpath)
    rep["zip_sha_matches"] = rep["zip_sha256"] == expected_sha
    sub = work / "sub"
    with zipfile.ZipFile(zpath) as zf:
        rep["zip_names"] = sorted(zf.namelist())
        zf.extractall(sub)
    rep["small_txt_at_root"] = (sub / "small.txt").is_file()

    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
        rep["nvidia_smi"] = smi.stdout.strip()
    except Exception as exc:  # noqa: BLE001
        rep["nvidia_smi"] = f"error {exc}"
    ver = subprocess.run([sys.executable, "-c",
                          "import torch,transformers,sklearn,pandas,joblib;"
                          "print(torch.__version__,torch.version.cuda,transformers.__version__,"
                          "sklearn.__version__,pandas.__version__,joblib.__version__,"
                          "torch.cuda.get_device_name(0))"], capture_output=True, text=True)
    rep["versions"] = ver.stdout.strip() or ver.stderr[-500:]
    print(f"{run_id}: {rep['nvidia_smi']} | {rep['versions']} | zip {rep['zip_sha256'][:12]} "
          f"small.txt={rep['small_txt_at_root']}", flush=True)

    env = {**os.environ, **_ENV}
    cases_in = Path("/root/pre/cases/input")
    labels_path = Path("/root/pre/cases/reference/labels.jsonl")
    res = work / "res"
    out = Path(OUT) / "preflight_v1" / run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "started.json").write_text(json.dumps({k: rep[k] for k in rep if k != "zip_names"}, default=str))
    out_vol.commit()
    t0 = time.time()
    # Stream ingestion stdout/stderr straight to the Volume and commit every 60 s, so a crash or a
    # lost client still leaves the per-call AIMO_LOG lines (RUN-S-046/047 lost everything).
    import threading

    stop = threading.Event()

    def _committer():
        while not stop.wait(60):
            try:
                out_vol.commit()
            except Exception:  # noqa: BLE001
                pass

    th = threading.Thread(target=_committer, daemon=True)
    th.start()
    with open(out / "ingestion_stdout.txt", "w") as fo, open(out / "ingestion_stderr.txt", "w") as fe:
        proc = subprocess.Popen([sys.executable, "-u", "/root/components/ingestion_program/ingestion.py",
                                 str(cases_in), str(res), str(sub), "--track", "small"],
                                stdout=fo, stderr=fe, text=True, env={**env, "PYTHONUNBUFFERED": "1"})
        rc = proc.wait()
    stop.set()
    rep["ingestion_wall_s"] = round(time.time() - t0, 1)
    rep["ingestion_returncode"] = rc

    class _Res:
        pass

    ing = _Res()
    ing.returncode = rc
    ing.stdout = (out / "ingestion_stdout.txt").read_text(errors="replace")
    ing.stderr = (out / "ingestion_stderr.txt").read_text(errors="replace")
    rep["ingestion_stdout"] = ing.stdout[-400000:]
    rep["ingestion_stderr"] = ing.stderr[-400000:]
    out_vol.commit()
    print(f"ingestion rc={ing.returncode} wall={rep['ingestion_wall_s']} s", flush=True)

    preds_path = res / "predictions.jsonl"
    preds = [json.loads(l) for l in preds_path.read_text().splitlines() if l.strip()] if preds_path.exists() else []
    cases = [json.loads(l) for l in (cases_in / "cases.jsonl").read_text().splitlines() if l.strip()]
    labels = {r["id"]: r["is_robust"] for r in
              (json.loads(l) for l in labels_path.read_text().splitlines() if l.strip())}
    rep["n_cases"] = len(cases)
    rep["n_predictions"] = len(preds)
    rep["n_valid"] = sum(1 for p in preds if p.get("valid") is True and type(p.get("is_robust")) is bool)
    rep["ingestion_summary"] = json.loads((res / "ingestion_summary.json").read_text()) \
        if (res / "ingestion_summary.json").exists() else None
    rep["n_true"] = sum(1 for p in preds if p.get("is_robust") is True)
    rep["predictions"] = {p["id"]: p.get("is_robust") for p in preds}

    score_in = work / "score_in"
    (score_in / "res").mkdir(parents=True)
    shutil.copytree(labels_path.parent, score_in / "ref")
    with (score_in / "res" / "predictions.jsonl").open("w") as fh:
        for p in preds:
            if p["id"] in labels:
                fh.write(json.dumps(p, sort_keys=True, separators=(",", ":")) + "\n")
    sc = subprocess.run([sys.executable, "/root/components/scoring_program/scoring.py",
                         str(score_in), str(work / "score_out"), "--track", "small"],
                        capture_output=True, text=True)
    rep["scoring_returncode"] = sc.returncode
    rep["scores_labeled34"] = json.loads((work / "score_out" / "scores.json").read_text()) \
        if (work / "score_out" / "scores.json").exists() else {"error": sc.stderr[-800:]}
    print(f"scores (34 labeled): {rep['scores_labeled34']}", flush=True)

    t0 = time.time()
    inv = subprocess.run([sys.executable, "/root/pre/preflight_invariance.py", "--submission", str(sub),
                          "--cases", str(cases_in / "cases.jsonl"), "--predictions", str(preds_path),
                          "--out", str(work / "invariance.json"), "--alone", str(int(alone)), "--seed", "0",
                          "--alone-models", alone_models, "--shuffled-models", shuffled_models],
                         capture_output=True, text=True, env=env)
    rep["invariance_wall_s"] = round(time.time() - t0, 1)
    rep["invariance"] = json.loads((work / "invariance.json").read_text()) \
        if (work / "invariance.json").exists() else {"passed": False, "error": inv.stderr[-2000:]}
    rep["invariance_stdout_tail"] = inv.stdout[-6000:]
    rep["invariance_stderr_tail"] = inv.stderr[-6000:]
    print(f"invariance passed={rep['invariance'].get('passed')} wall={rep['invariance_wall_s']} s", flush=True)

    rep["aimo_log"] = [json.loads(l[len("AIMO_LOG "):]) for l in ing.stderr.splitlines()
                       if l.startswith("AIMO_LOG ")]
    rep["invariance_aimo_log"] = [json.loads(l[len("AIMO_LOG "):]) for l in inv.stderr.splitlines()
                                  if l.startswith("AIMO_LOG ")]
    rep["total_container_s"] = round(time.time() - t_start, 1)
    out = Path(OUT) / "preflight_v1" / run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "preflight.json").write_text(json.dumps(rep, indent=1, default=str))
    out_vol.commit()
    return rep


def _check_ledger(run_id: str) -> None:
    ledger = WORK / "compute_ledger.jsonl"
    rows = [json.loads(l) for l in ledger.read_text(encoding="utf-8").splitlines() if l.strip()] \
        if ledger.exists() else []
    hit = [r for r in rows if r.get("run_id") == run_id]
    if not hit or hit[-1].get("actual_dollars") is not None:
        raise SystemExit(f"refusing to launch: no open ledger estimate for {run_id} "
                         f"(run compute_ledger.py estimate first)")


@app.local_entrypoint()
def main(run_id: str, zip: str = str(DEFAULT_ZIP), gpu: str = GPU, alone: int = 1,
         alone_models: str = "", shuffled_models: str = "", spawn: bool = False):
    _check_ledger(run_id)
    if gpu not in GPU_FUNCTIONS:
        raise SystemExit(f"unknown --gpu {gpu}; choose one of {sorted(GPU_FUNCTIONS)}")
    zpath = Path(zip)
    if not zpath.is_absolute():
        zpath = REPO / zpath
    data = zpath.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    print(f"{run_id}: preflight of {zpath.name} sha256 {sha[:12]} on {gpu} "
          f"(alone {alone} for {alone_models or 'all'}; shuffled for {shuffled_models or 'all'})")
    out = WORK / "data" / "modal" / run_id
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if spawn:
        # Fire and forget (use with `modal run --detach`): the container writes everything to the
        # aimo-features Volume, so a killed or disconnected local client cannot cancel or lose it.
        call = GPU_FUNCTIONS[gpu].spawn(run_id, data, sha, alone, alone_models, shuffled_models)
        print(f"{run_id}: spawned {call.object_id}; poll `modal volume ls aimo-features preflight_v1/{run_id}`, "
              f"then `modal volume get aimo-features preflight_v1/{run_id}/preflight.json`")
        return
    rep = GPU_FUNCTIONS[gpu].remote(run_id, data, sha, alone, alone_models, shuffled_models)
    wall = round(time.time() - t0, 1)
    for key in ("ingestion_stdout", "ingestion_stderr"):
        (out / f"{key}.txt").write_text(rep.pop(key, ""), encoding="utf-8")
    (out / "preflight.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    timing = {"run_id": run_id, "gpu": gpu, "app": "aimo-preflight-v1", "wall_s": wall,
              "container_s": rep.get("total_container_s"), "ingestion_wall_s": rep.get("ingestion_wall_s"),
              "invariance_wall_s": rep.get("invariance_wall_s"), "zip_sha256": sha}
    (out / "timing.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
    print(json.dumps({k: rep.get(k) for k in (
        "zip_sha_matches", "small_txt_at_root", "nvidia_smi", "versions", "n_cases", "n_predictions",
        "n_valid", "n_true", "ingestion_summary", "scores_labeled34", "ingestion_wall_s",
        "invariance_wall_s", "total_container_s")}, indent=1, default=str))
    print(f"invariance passed={rep.get('invariance', {}).get('passed')}; local wall {wall} s; wrote {out}")
