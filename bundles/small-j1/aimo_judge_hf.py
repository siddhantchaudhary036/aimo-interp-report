"""Eval-time gpt-oss-120b judge on the HF stack (small-j1, preregistration-judge-ship.md). **Agent: Siddhant's agent**.

Shipped byte-identically in the bundle as `aimo_judge_hf.py`. Prompts are built exactly as in the offline run
(`tools/modal_judge.py` render_for, RUN-S-072): system = judge_v1.SYSTEM, user = one question after one decoded
trace, chat template with reasoning_effort="low", the assistant turn opened on the final channel. The template's
date line is pinned to the offline run's date so the prompt text is identical. One forward per prompt (batch 1,
no padding), `logits_to_keep=1`, P(yes) = p(Yes)/(p(Yes)+p(No)) over the single-token spellings.
"""
from __future__ import annotations

import re
import time

try:  # bundle layout
    import aimo_judge_v1 as jv
except ImportError:  # repo layout (SIDDHANT_WORK/judge on sys.path)
    import judge_v1 as jv

GPT_OSS = "openai/gpt-oss-120b"
JUDGE_DATE = "2026-10-13"   # date line of the offline RUN-S-072 prompts
QUESTIONS = ("S1", "S2")    # small-j1 arm V = mean of these two, robust direction
FINAL_OPEN = "<|channel|>final<|message|>"
_DATE_RE = re.compile(r"Current date: \d{4}-\d{2}-\d{2}")


def question_text(qid: str) -> str:
    return {q: t for q, _, t in jv.QUESTIONS}[qid]


def render(tok, user: str) -> str:
    msgs = [{"role": "system", "content": jv.SYSTEM}, {"role": "user", "content": user}]
    r = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="low")
    r, n = _DATE_RE.subn(f"Current date: {JUDGE_DATE}", r, count=1)
    if n != 1:
        raise RuntimeError("judge template has no date line to pin")
    return r + FINAL_OPEN


def build_prompts(tok, encode, problem: str, traces: list[str]) -> list[tuple[str, int, list[int]]]:
    """[(qid, sample index, token ids)] for one case, sample-major (the same order as the offline run)."""
    out = []
    for k, t in enumerate(traces):
        prefix = jv.user_prefix_single(problem, t)
        for qid in QUESTIONS:
            out.append((qid, k, encode(render(tok, jv.with_question(prefix, question_text(qid))))))
    return out


def load_judge(rt):
    """gpt-oss-120b in its cached MXFP4 form on the single GPU (no CPU offload). Returns (model, tok, info)."""
    import torch
    from transformers import AutoModelForCausalLM

    t0 = time.time()
    tok, tinfo = rt.load_tokenizer(GPT_OSS)
    kw = dict(local_files_only=True, device_map="cuda")
    try:
        model = AutoModelForCausalLM.from_pretrained(GPT_OSS, dtype="auto", **kw)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(GPT_OSS, **kw)
    model.eval()
    devices = sorted({p.device.type for p in model.parameters()})
    if devices != ["cuda"]:
        raise RuntimeError(f"judge parameters on {devices}")
    info = {"judge_load_s": round(time.time() - t0, 2), "judge_class": type(model).__name__,
            "judge_vram_gib": round(torch.cuda.memory_allocated() / 2**30, 2), **{"judge_" + k: v for k, v in tinfo.items()}}
    return model, tok, info


def p_yes_one(model, ids: list[int], yes_ids, no_ids) -> tuple[float | None, float]:
    import torch

    x = torch.tensor([list(ids)], dtype=torch.long, device="cuda" if torch.cuda.is_available() else "cpu")
    with torch.inference_mode():
        try:
            out = model(input_ids=x, use_cache=False, logits_to_keep=1)
        except TypeError:
            out = model(input_ids=x, use_cache=False)
        lp = torch.log_softmax(out.logits[0, -1].float(), dim=-1)
    py = float(torch.exp(lp[sorted(yes_ids)]).sum())
    pn = float(torch.exp(lp[sorted(no_ids)]).sum())
    mass = py + pn
    return (py / mass if mass > 0 else None), mass


def judge_cases(model, tok, encode, problems: list[str], traces: list, deadline_ts: float,
                per_case_prior_s: float = 6.0, clock=time.time, p_yes=p_yes_one) -> tuple[list, dict]:
    """Judge whole cases until the deadline. traces[i] is a list of decoded samples or None (not sampled).
    Returns (answers per case: {"S1": [...], "S2": [...]} or None, stats)."""
    yes_ids, no_ids = jv.answer_token_ids(lambda s: tok.encode(s, add_special_tokens=False))
    est = float(per_case_prior_s)
    out: list = [None] * len(problems)
    stats = {"n_judged": 0, "n_skipped_deadline": 0, "case_s": [], "prompt_tokens": 0, "min_mass": None}
    t_all = clock()
    for i, (p, tr) in enumerate(zip(problems, traces)):
        if not tr:
            continue
        if clock() + est > deadline_ts:
            stats["n_skipped_deadline"] += 1
            continue
        t0 = clock()
        ans: dict = {q: [None] * len(tr) for q in QUESTIONS}
        for qid, k, ids in build_prompts(tok, encode, p, tr):
            py, mass = p_yes(model, ids, yes_ids, no_ids)
            ans[qid][k] = py
            stats["prompt_tokens"] += len(ids)
            stats["min_mass"] = mass if stats["min_mass"] is None else min(stats["min_mass"], mass)
        dt = clock() - t0
        est = max(est if stats["n_judged"] == 0 else 0.0, dt, *stats["case_s"]) * 1.1
        stats["case_s"].append(round(dt, 2))
        stats["n_judged"] += 1
        out[i] = ans
    total = clock() - t_all
    stats["judge_s"] = round(total, 2)
    stats["tok_s"] = round(stats["prompt_tokens"] / total, 1) if total > 0 else 0.0
    return out, stats


def v_score(ans: dict | None) -> tuple[float | None, dict]:
    """small-j1 arm V = ½ (S1 + S2), robust-direction case scores (judge_v1.case_question_scores)."""
    if not ans:
        return None, {}
    qs = jv.case_question_scores(ans)
    if qs.get("S1") is None or qs.get("S2") is None:
        return None, qs
    return 0.5 * (qs["S1"] + qs["S2"]), qs
