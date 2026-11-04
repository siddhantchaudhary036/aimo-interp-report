"""Small-track submission `small-j1`: gpt-oss-120b verification judge over the model's own E1 samples (REC-S-065).

**Agent: Siddhant's agent.** Pre-registration `SIDDHANT_WORK/preregistration-judge-ship.md`; constants
`experiments/J1-FINAL`. Experimental upload by Siddhant's decision: the two questions were chosen on a leaked
development split (comparison only) and the threshold is fit on train-main-v2 alone (RUN-S-073).

    per call:  sample E1 with the target (K 4 x 4,096, small-v3-1's sampler and global budget)
               -> free the target -> load gpt-oss-120b -> judge each sampled case -> free gpt-oss
    per case:  S1 = P(general method, not small cases), S2 = P(checks a result), each averaged over K samples
               V = (S1 + S2) / 2;  robust iff V >= tau (0.1198)
    fallbacks: sampled but not judged -> small-v4's RA rule; not sampled -> True. Never raises.

Each prediction depends only on (model_id, problem text), the case's own samples and shipped constants; the
budget's record of which models were called changes only which cases get sampled or judged (logged).
stdout lines carry no braces; `AIMO_LOG {...}` JSON lines go to stderr.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path

_T0 = time.time()  # global budget clock: solution.py import
HERE = Path(__file__).resolve().parent
TAG = "[small-j1]"
FALLBACK_CONSTANT = True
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
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import aimo_j_sampler as sj
    import aimo_judge_hf as jh
    import aimo_v1_runtime as rt
    import aimo_v3_budget as bg
    import aimo_v3_features as fv3

    return rt, fv3, sj, bg, jh


def _environment() -> dict:
    info = {"python": sys.version.split()[0], "cuda": False, "device": "cpu"}
    try:
        import torch
        import transformers

        info.update(torch=torch.__version__, torch_cuda=torch.version.cuda,
                    transformers=transformers.__version__, cuda=bool(torch.cuda.is_available()))
        if info["cuda"]:
            props = torch.cuda.get_device_properties(0)
            info.update(device=torch.cuda.get_device_name(0), capability=f"{props.major}.{props.minor}",
                        vram_gib=round(props.total_memory / 2**30, 1), n_gpus=torch.cuda.device_count())
    except Exception as exc:  # noqa: BLE001
        info["env_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    return info


def case_id(problem) -> str:
    return hashlib.sha256(str(problem).encode("utf-8")).hexdigest()[:12]


def _budget(bg, cfg):
    if _STATE["budget"] is None:
        b = cfg.get("budget", {})
        _STATE["budget"] = bg.GlobalBudget(float(bg.cfg_value(b, "total_s")), _T0, bg.cfg_value(b, "weights"))
    return _STATE["budget"]


# --------------------------------------------------------------------------- GPU hooks (stubbed in tests)

def _load_model(rt, model_id):
    return rt.load_model(model_id, device="cuda")


def _sample(sj, model, tok, problems, deadline_ts, model_id, cfg):
    return sj.sample_e1_budget(model, tok, problems, deadline_ts, model_id, K=int(cfg["k_eval"]),
                               cap=int(cfg["cap_eval"]), budget_cfg=cfg.get("budget"))


def _load_judge(jh, rt):
    return jh.load_judge(rt)


def _judge(jh, rt, model, tok, problems, traces, deadline_ts, cfg):
    return jh.judge_cases(model, tok, lambda s: rt.encode_prompt(tok, s), problems, traces, deadline_ts,
                          per_case_prior_s=float(cfg["judge"]["per_case_prior_s"]))


def _free(rt) -> None:
    try:
        rt.free_model(None)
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


# --------------------------------------------------------------------------- decision (pure, unit tested)

def decide_case(case: dict, ans, cfg: dict, model_id: str, fv3, jh) -> dict:
    """V >= tau when judged; small-v4 RA when sampled but not judged; True when not sampled."""
    feats = None if (case.get("truncated") or case.get("error")) else case.get("features")
    if not feats:
        reason = case.get("skip_reason") or ("feature_error" if case.get("error") else "no_features")
        return {"pred": True, "path": f"fallback_true:{reason}", "score": None}
    v, qs = jh.v_score(ans)
    if v is not None and math.isfinite(v):
        return {"pred": bool(v >= float(cfg["tau"])), "path": "judge_V", "score": v,
                "S1": qs.get("S1"), "S2": qs.get("S2")}
    ra = cfg["ra_fallback"]
    d = fv3.decide("RA", feats, ra["normalizers"][model_id], math.nan, float(ra["tau"]), float(ra["tau"]))
    path = "fallback_RA" if d["path"] == "RA" else "fallback_true:non_finite_ra"
    return {"pred": bool(d["pred"]), "path": path, "score": d.get("score")}


# --------------------------------------------------------------------------- one call

def _trace_predict(model_id: str, problems: list, cfg: dict, t_call: float):
    rt, fv3, sj, bg, jh = _modules()
    n = len(problems)
    budget = _budget(bg, cfg)
    deadline_ts, binfo = budget.call_deadline(model_id)
    share = max(0.0, deadline_ts - time.time())
    jc = cfg["judge"]
    reserve = min(float(jc["reserve_max_frac"]) * share, float(jc["reserve_base_s"]) + n * float(jc["reserve_per_case_s"]))
    sample_deadline = deadline_ts - reserve
    info: dict = {"budget_" + k: v for k, v in binfo.items()}
    info["judge_reserve_s"] = round(reserve, 1)
    _log("budget", model_id=model_id, n=n, judge_reserve_s=round(reserve, 1), **binfo)
    if sample_deadline - time.time() < float(cfg.get("min_call_s", 30.0)):
        info["path"] = "constant: budget exhausted"
        return [bool(FALLBACK_CONSTANT)] * n, info
    _reset_peak()
    model = tok = None
    try:
        t0 = time.time()
        model, tok, linfo = _load_model(rt, model_id)
        info.update(load_s=round(time.time() - t0, 2), model_class=(linfo or {}).get("class"),
                    tokenizer_replaced=(linfo or {}).get("tokenizer_replaced"))
        res = _sample(sj, model, tok, problems, sample_deadline, model_id, cfg)
        traces = []
        for case in res["cases"]:
            ok = not (case.get("truncated") or case.get("error")) and case.get("features") and case.get("gens")
            traces.append([tok.decode(list(g), skip_special_tokens=True) for g in case["gens"]] if ok else None)
    finally:
        model = None
        _free(rt)
    info.update({"gen_" + k: v for k, v in res.get("stats", {}).items()})
    if len(res["cases"]) != n:
        raise RuntimeError(f"sampler returned {len(res['cases'])} cases for {n} problems")

    answers: list = [None] * n
    jmodel = jtok = None
    if any(traces) and deadline_ts - time.time() > float(jc["min_judge_s"]):
        try:
            jmodel, jtok, jinfo = _load_judge(jh, rt)
            info.update(jinfo)
            answers, jstats = _judge(jh, rt, jmodel, jtok, problems, traces, deadline_ts, cfg)
            info.update({"judge_" + k: v for k, v in jstats.items() if k != "case_s"})
            cs = jstats.get("case_s") or []
            info["judge_s_per_case_mean"] = round(sum(cs) / len(cs), 2) if cs else None
            info["judge_s_per_case_max"] = max(cs) if cs else None
        except Exception as exc:  # noqa: BLE001 - judge failure -> RA fallback for the sampled cases
            info["judge_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
            answers = [None] * n
        finally:
            jmodel = jtok = None
            _free(rt)
    else:
        info["judge_skipped"] = "no sampled cases" if not any(traces) else "no time left"

    preds, paths = [], {}
    for problem, case, ans in zip(problems, res["cases"], answers):
        d = decide_case(case, ans, cfg, model_id, fv3, jh)
        paths[d["path"]] = paths.get(d["path"], 0) + 1
        preds.append(bool(d["pred"]))
        f = case.get("features") or {}
        _log("case", model_id=model_id, case=case_id(problem), pred=d["pred"], path=d["path"], score=d["score"],
             tau=cfg["tau"], S1=d.get("S1"), S2=d.get("S2"), agree=f.get("agree"),
             n_finished_within_cap=f.get("n_finished_within_cap"), skip_reason=case.get("skip_reason"))
    info["paths"] = paths
    info["path"] = "judge" if set(paths) <= {"judge_V"} else "judge with degraded cases"
    return preds, info


def are_robust(model_id, reasoning_effort="default", problems=None, **kwargs):
    """gpt-oss verification judge over E1 samples; per-case fallbacks; never raises."""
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
        elif cfg.get("mode") != "judge" or cfg.get("arm") != "V":
            path = f"constant: unsupported mode/arm {cfg.get('mode')}/{cfg.get('arm')}"
        elif model_id not in cfg.get("ra_fallback", {}).get("normalizers", {}):
            path = "constant: unknown model"
        elif not env.get("cuda"):
            path = "constant: no cuda"
        else:
            predictions, info = _trace_predict(model_id, [str(p) for p in problems], cfg, t_call)
            path = info.pop("path", "judge")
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
