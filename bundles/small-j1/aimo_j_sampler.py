"""Budget-aware E1 sampling for Submission 3 (REC-S-050; prereg-sub3 §7). **Agent: Siddhant's agent**.

Shipped byte-identically in the bundle as `aimo_v3_sampler.py`. The sampling itself is sampler_v2's
(`aimo_v2_sampler` / `sampler_v2`): the same per-case Gumbel processor through `generate_rows`, the
same forced-answer pass and the same feature code, so a case's samples depend only on
(problem, k, t), not on its batch-mates or on this schedule. What changes is scheduling only:

- jobs are ordered by (prompt length, case, k) and batches hold whole cases (a multiple of K
  sequences, at most `max_seqs`, KV-aware as sampler_v2);
- a batch starts only if its estimated time plus the forced-answer reserve fits before the call's
  deadline (`budget_v3.plan_batch`); the estimate starts from a conservative prior and is rescaled
  by each finished batch's measured seconds per step (the largest ratio seen so far);
- CUDA out-of-memory halves the batch and retries; cases that never run are marked
  `truncated` with `skip_reason` "budget" (never started) or "deadline" (stopped mid-batch).
"""
from __future__ import annotations

import math
import time

try:  # bundle layout
    import aimo_v1_runtime as rt
    import aimo_v2_features as fv
    import aimo_v2_sampler as sp
    import aimo_v3_budget as bg
except ImportError:  # repo layout (SIDDHANT_WORK/v1, v2, v3 on sys.path)
    import runtime as rt
    import features_v2 as fv
    import sampler_v2 as sp
    import budget_v3 as bg


def _is_oom(exc: BaseException) -> bool:
    name = type(exc).__name__
    return name == "OutOfMemoryError" or "out of memory" in str(exc).lower()


def _empty_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def _forced_with_retry(model, tok, prefixes, deadline_ts, bs, K, stats):
    """sampler_v2.forced_answers with OOM back-off (bs -> bs/2 ... -> 1)."""
    bs = max(1, int(bs))
    while True:
        try:
            return sp.forced_answers(model, tok, prefixes, deadline_ts, bs)
        except Exception as exc:  # noqa: BLE001
            if not _is_oom(exc) or bs <= 1 or time.time() >= deadline_ts:
                raise
            stats["oom_retries"] += 1
            _empty_cache()
            bs = max(1, bs // 2)


def sample_e1_budget(model, tok, problems, deadline_ts: float, model_id: str, K: int = fv.K_EVAL,
                     cap: int = fv.CAP_EVAL, budget_cfg: dict | None = None, clock=time.time) -> dict:
    """E1 features for one are_robust call under one deadline (generation + forced answers).

    Returns {"cases": [...], "stats": {...}} like sampler_v2.sample_e1; each case also carries
    `skip_reason` (None, "budget", "deadline" or "forced_missing")."""
    problems = [str(p) for p in problems]
    n = len(problems)
    K = int(K)
    prompt_ids = [rt.encode_prompt(tok, rt.build_prompt(tok, p)) for p in problems]
    seeds = [sp.case_seed(p) for p in problems]
    case_order = sorted(range(n), key=lambda i: (len(prompt_ids[i]), i))
    jobs = [(i, k) for i in case_order for k in range(K)]
    max_len = (max(len(x) for x in prompt_ids) if prompt_ids else 0) + int(cap) + 16
    bs_mem = sp.batch_size_for(model, max_len, max(1, len(jobs)))
    want = min(int(bg.cfg_value(budget_cfg, "max_seqs")), bs_mem)
    want = bg.round_to_k(want, K) or max(1, want)
    stats = {"K": K, "cap": int(cap), "bs_mem": int(bs_mem), "bs_plan": int(want), "n_batches": 0,
             "batch_sizes": [], "batch_s": [], "s_per_step": [], "scale": 1.0, "oom_retries": 0,
             "gen_s": 0.0, "new_tokens": 0, "deadline_tripped": False, "n_jobs": len(jobs)}
    rows: list = [None] * len(jobs)
    skip = [None] * len(jobs)
    pad_id = tok.pad_token_id
    scale, pos, done = 1.0, 0, 0
    t_gen0 = clock()
    while pos < len(jobs):
        now = clock()
        b = bg.plan_batch(model_id, min(want, len(jobs) - pos), K, cap, now, deadline_ts, done, scale, budget_cfg)
        if b <= 0:
            for j in range(pos, len(jobs)):
                rows[j] = {"gen": [], "lps": [], "finished": False, "truncated": True}
                skip[j] = "budget"
            break
        idx = list(range(pos, pos + b))
        gen_deadline = deadline_ts - bg.forced_reserve_s(done + b, budget_cfg)
        t0 = clock()
        try:
            got, st = sp.generate_rows(model, [prompt_ids[jobs[j][0]] for j in idx],
                                       [sp.row_seed(seeds[jobs[j][0]], jobs[j][1]) for j in idx],
                                       cap, pad_id, gen_deadline, b)
        except Exception as exc:  # noqa: BLE001
            if not _is_oom(exc):
                raise
            stats["oom_retries"] += 1
            _empty_cache()
            smaller = bg.round_to_k(b // 2, K)
            if smaller >= K:
                want = smaller
                continue
            for j in idx:  # even K sequences do not fit: these cases take the fallback
                rows[j] = {"gen": [], "lps": [], "finished": False, "truncated": True}
                skip[j] = "oom"
            pos += b
            continue
        dt = clock() - t0
        for j, r in zip(idx, got):
            rows[j] = r
            if r["truncated"]:
                skip[j] = "deadline"
        steps = max([len(r["gen"]) + int(r["finished"]) for r in got] + [1])
        sps = dt / steps
        prior = bg.step_prior(model_id, b, budget_cfg)
        if prior > 0 and math.isfinite(sps):
            scale = max(scale, sps / prior)
        stats["n_batches"] += 1
        stats["batch_sizes"].append(b)
        stats["batch_s"].append(round(dt, 1))
        stats["s_per_step"].append(round(sps, 4))
        stats["new_tokens"] += int(st.get("new_tokens", 0))
        stats["deadline_tripped"] = stats["deadline_tripped"] or bool(st.get("deadline_tripped"))
        done += b
        pos += b
    stats["gen_s"] = round(clock() - t_gen0, 2)
    stats["scale"] = round(scale, 3)
    stats["tok_s"] = round(stats["new_tokens"] / stats["gen_s"], 1) if stats["gen_s"] > 0 else 0.0

    need = [j for j, r in enumerate(rows) if not r["truncated"] and not (r["finished"] and len(r["gen"]) <= cap)]
    t0 = clock()
    forced = _forced_with_retry(model, tok, [(prompt_ids[jobs[j][0]], rows[j]["gen"][:cap]) for j in need],
                                deadline_ts, max(1, want), K, stats) if need else []
    stats["forced_s"] = round(clock() - t0, 2)
    fmap = dict(zip(need, forced))

    # ---- features: the sampler_v2.sample_e1 construction, unchanged
    decode = lambda ids: tok.decode(list(ids), skip_special_tokens=False)  # noqa: E731
    close_ids = rt.encode_prompt(tok, rt.THINK_CLOSE)
    cases = [{"seed_case": seeds[i], "truncated": False, "features": None, "error": None, "skip_reason": None}
             for i in range(n)]
    prims = {i: [] for i in range(n)}
    by_case: dict = {i: [] for i in range(n)}
    for j, (i, k) in enumerate(jobs):
        by_case[i].append((k, j))
    for i in range(n):
        for k, j in sorted(by_case[i]):  # sample order k = 0..K-1, as sampler_v2
            r = rows[j]
            if cases[i]["truncated"]:
                continue
            if r["truncated"] or (j in fmap and fmap[j] is None):
                cases[i]["truncated"] = True
                cases[i]["skip_reason"] = skip[j] or "forced_missing"
                continue
            fin = r["finished"] and len(r["gen"]) <= cap
            f = fmap.get(j)
            answer = rt.parse_answer(decode(r["gen"])) if fin else f["answer"]
            prims[i].append(fv.sample_primitives(r["gen"], r["lps"], r["finished"], answer, decode, close_ids,
                                                 forced_logconf=None if fin else f["logconf"], cap=cap))
    for i in range(n):
        if cases[i]["truncated"]:
            continue
        try:
            feats = fv.case_features(prims[i])
            feats["mean_n_gen"] = sum(p["n_gen"] for p in prims[i]) / max(1, len(prims[i]))
            cases[i]["features"] = feats
            cases[i]["gens"] = [list(rows[j]["gen"][:cap]) for _k, j in sorted(by_case[i])]  # small-j1: judge input
        except Exception as exc:  # noqa: BLE001 - a feature error is a per-case fallback
            cases[i]["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    n_rows = len(rows)
    stats.update({
        "n_forced": len(need), "n_forced_missing": sum(1 for j in need if fmap.get(j) is None),
        "n_seqs": n_rows,
        "cap_hit_rate": round(sum(1 for r in rows if not r["finished"] and not r["truncated"]) / n_rows, 3) if n_rows else 0.0,
        "n_truncated_cases": sum(1 for c in cases if c["truncated"]),
        "n_budget_skipped_cases": sum(1 for c in cases if c["skip_reason"] == "budget"),
    })
    return {"cases": cases, "stats": stats}
