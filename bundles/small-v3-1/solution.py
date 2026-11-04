"""Small-track submission `small-v3-1`: arm RA at E1 (small-v2's rule) + small-v3's global wall-clock budget.

**Agent: Siddhant's agent.** REC-S-057. small-v2's prediction rule, unchanged:

    z_f = (f - mu[m, f]) / sd[m, f]                 (frozen prereg-sub2 normalizers)
    RA  = 0.5 * (Phi(-z_wait) + Phi(z_ansminp))
    robust  iff  RA >= 0.388566004546               (one global tau, prereg-sub2 / SUB2-DECISION)

What changes from small-v2 is runtime safety only (REC-S-050, as in small-v3): each call gets a weighted
share of one 2,700 s budget counted from import, generation batches hold whole cases and start only when
they fit (aimo_v3_sampler), OOM halves the batch, and cases that never run return True with
`skip_reason` logged. What changes from small-v3: no B1 member and no helper-model loads (B1 carried a
per-model offset and flipped 2 val cases the wrong way, RUN-S-055). This rule was chosen after a val
result and is labelled so; it is not new evidence for RA.

Each prediction depends only on (model_id, problem text) and shipped constants; the budget's record of
which models were already called changes only which cases get sampled (the logged wall-clock fallback).
Never raises. stdout lines carry no braces; `AIMO_LOG {...}` JSON lines go to stderr.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path

_T0 = time.time()  # global budget clock: solution.py import (ingestion imports right before the calls)
HERE = Path(__file__).resolve().parent
TAG = "[small-v3-1]"
FALLBACK_CONSTANT = True  # pre-registered fallback (prereg-sub2 §8, prereg-sub3 §7)
_STATE: dict = {"budget": None}


def _log(event: str, **fields) -> None:
    """One key=value line on stdout (braces replaced) plus one `AIMO_LOG {json}` line on stderr."""
    try:
        text = " ".join(f"{k}={v}" for k, v in fields.items())
        text = text.replace("{", "(").replace("}", ")")
        print(f"{TAG} {event} {text}", flush=True)
        print("AIMO_LOG " + json.dumps({"event": event, **fields}, default=str), file=sys.stderr, flush=True)
    except Exception:  # noqa: BLE001 - logging must never break a batch
        pass


def _count(problems) -> int:
    try:
        return len(problems) if problems is not None else 0
    except Exception:  # noqa: BLE001
        return 0


def _load_config() -> dict:
    with open(HERE / "config.json", encoding="utf-8") as handle:
        return json.load(handle)


def _modules():
    """(runtime, features_v2, features_v3, sampler_v3, budget) shipped next to this file."""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import aimo_v1_runtime as rt
    import aimo_v2_features as fv
    import aimo_v3_budget as bg
    import aimo_v3_features as fv3
    import aimo_v3_sampler as s3

    return rt, fv, fv3, s3, bg


def _environment() -> dict:
    info = {"python": sys.version.split()[0], "cuda": False, "device": "cpu"}
    try:
        import torch
        import transformers

        info.update(torch=torch.__version__, torch_cuda=torch.version.cuda,
                    transformers=transformers.__version__, cuda=bool(torch.cuda.is_available()))
        if info["cuda"]:
            props = torch.cuda.get_device_properties(0)
            info.update(device=torch.cuda.get_device_name(0),
                        capability=f"{props.major}.{props.minor}",
                        vram_gib=round(props.total_memory / 2**30, 1),
                        n_gpus=torch.cuda.device_count())
    except Exception as exc:  # noqa: BLE001
        info["env_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    return info


def case_id(problem) -> str:
    """Log key of a case: first 12 hex digits of sha256(problem text)."""
    return hashlib.sha256(str(problem).encode("utf-8")).hexdigest()[:12]


def _budget(bg, cfg):
    if _STATE["budget"] is None:
        b = cfg.get("budget", {})
        _STATE["budget"] = bg.GlobalBudget(float(bg.cfg_value(b, "total_s")), _T0, bg.cfg_value(b, "weights"))
    return _STATE["budget"]


# --------------------------------------------------------------------------- GPU hooks (stubbed in tests)

def _load_model(rt, model_id):
    return rt.load_model(model_id, device="cuda")


def _sample(s3, model, tok, problems, deadline_ts, model_id, cfg):
    return s3.sample_e1_budget(model, tok, problems, deadline_ts, model_id, K=int(cfg["k_eval"]),
                               cap=int(cfg["cap_eval"]), budget_cfg=cfg.get("budget"))


def _free(rt) -> None:
    try:
        rt.free_model(None)  # gc.collect + torch.cuda.empty_cache after the caller dropped its refs
    except Exception:  # noqa: BLE001
        pass


def _peak_vram_gib():
    try:
        import torch

        return round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        return None


def _reset_peak() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:  # noqa: BLE001
        pass


# --------------------------------------------------------------------------- one call

def _trace_predict(model_id: str, problems: list, cfg: dict, t_call: float):
    """Budget, load, sample, score. Returns (predictions, call info). Raises only to the caller's guard."""
    rt, fv, fv3, s3, bg = _modules()
    n = len(problems)
    budget = _budget(bg, cfg)
    deadline_ts, binfo = budget.call_deadline(model_id)
    info: dict = {"budget_" + k: v for k, v in binfo.items()}
    _log("budget", model_id=model_id, n=n, **binfo)
    if deadline_ts - time.time() < float(cfg.get("min_call_s", 30.0)):
        info["path"] = "constant: budget exhausted"
        return [bool(FALLBACK_CONSTANT)] * n, info
    _reset_peak()
    model = tok = None
    try:
        t0 = time.time()
        model, tok, linfo = _load_model(rt, model_id)
        info.update(load_s=round(time.time() - t0, 2), model_class=(linfo or {}).get("class"),
                    tokenizer_replaced=(linfo or {}).get("tokenizer_replaced"))
        res = _sample(s3, model, tok, problems, deadline_ts, model_id, cfg)
    finally:
        model = tok = None
        _free(rt)
    info.update({"gen_" + k: v for k, v in res.get("stats", {}).items()})
    norm_m = cfg["normalizers"]["trace"][model_id]
    preds, paths = [], {}
    for problem, case in zip(problems, res["cases"]):
        feats = None if (case.get("truncated") or case.get("error")) else case.get("features")
        d = fv3.decide("RA", feats, norm_m, math.nan, float(cfg["tau"]), float(cfg["tau"]))
        path = d["path"]
        if path == "fallback_true":
            path = f"fallback_true:{case.get('skip_reason') or ('feature_error' if case.get('error') else 'no_features')}"
        elif not (isinstance(d["score"], float) and math.isfinite(d["score"])):
            path = "fallback_true:non_finite_score"
        paths[path] = paths.get(path, 0) + 1
        preds.append(bool(d["pred"]))
        f = case.get("features") or {}
        mem = d.get("members") or {}
        z = d.get("z") or {}
        _log("case", model_id=model_id, case=case_id(problem), pred=d["pred"], path=path, score=d["score"],
             tau=cfg["tau"], m_wait=mem.get("wait"), m_ans=mem.get("ans"), z_wait=z.get("wait"),
             z_ansminp=z.get("ansminp"), agree=f.get("agree"), wait=f.get("wait"), ansminp=f.get("ansminp"),
             tailconf=f.get("tailconf"), n_finished_within_cap=f.get("n_finished_within_cap"),
             mean_n_gen=f.get("mean_n_gen"), skip_reason=case.get("skip_reason"))
    if len(preds) != n:
        raise RuntimeError(f"sampler returned {len(preds)} cases for {n} problems")
    info["paths"] = paths
    info["path"] = "trace" if set(paths) <= {"RA"} else "trace with degraded cases"
    return preds, info


def are_robust(model_id, reasoning_effort="default", problems=None, **kwargs):
    """RA at E1 with a global budget; per-case fallback True; never raises."""
    if problems is None and kwargs.get("problems") is not None:
        problems = kwargs["problems"]
    if problems is None and isinstance(reasoning_effort, (list, tuple)):  # legacy 2-arg call
        problems, reasoning_effort = reasoning_effort, "default"
    n = _count(problems)
    predictions = [bool(FALLBACK_CONSTANT) for _ in range(n)]
    t_call = time.time()
    path = "constant"
    try:
        cfg = _load_config()
        env = _environment()
        _log("call_start", model_id=model_id, reasoning_effort=reasoning_effort, n=n, mode=cfg.get("mode"),
             arm=cfg.get("arm"), tau=cfg.get("tau"), K=cfg.get("k_eval"), cap=cfg.get("cap_eval"),
             since_import_s=round(t_call - _T0, 1), **env)
        info: dict = {}
        if n == 0:
            path = "constant: empty batch"
        elif cfg.get("mode") != "trace" or cfg.get("arm") != "RA":
            path = f"constant: unsupported mode/arm {cfg.get('mode')}/{cfg.get('arm')}"
        elif model_id not in cfg.get("normalizers", {}).get("trace", {}):
            path = "constant: unknown model"
        elif not env.get("cuda"):
            path = "constant: no cuda"
        else:
            predictions, info = _trace_predict(model_id, [str(p) for p in problems], cfg, t_call)
            path = info.pop("path", "trace")
        call_s = round(time.time() - t_call, 2)
        _log("call_end", model_id=model_id, n=n, fallback_path=path, n_true=sum(predictions),
             true_share=round(sum(predictions) / n, 3) if n else None, call_s=call_s,
             call_s_per_case=round(call_s / n, 2) if n else None, since_import_s=round(time.time() - _T0, 1),
             peak_vram_gib=_peak_vram_gib(), **info)
    except Exception as exc:  # noqa: BLE001 - never raise: an exception invalidates the batch
        path = f"constant: exception {type(exc).__name__}"
        predictions = [bool(FALLBACK_CONSTANT) for _ in range(n)]
        _log("call_error", model_id=model_id, n=n, fallback_path=path, error=str(exc)[:300],
             call_s=round(time.time() - t_call, 2))
    if len(predictions) != n:
        predictions = [bool(FALLBACK_CONSTANT) for _ in range(n)]
    return [bool(x) for x in predictions]
