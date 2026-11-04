"""Global wall-clock budget across are_robust calls (REC-S-050; prereg-sub3 §7). **Agent: Siddhant's agent**.

Pure Python (stdlib only); shipped byte-identically in the bundle as `aimo_v3_budget.py`.

Why: ingestion calls are_robust once per model and writes predictions.jsonl only after the last
call, so a run that passes 3,600 s loses every prediction. small-v2 gave each call n x 170 x 0.6 s,
which sums past 3,600 s at test scale (RUN-S-048/-050). Here every call gets a share of what is
left of one global budget, and a generation batch starts only if it is expected to finish.

Nothing here reads a prediction or a label: the set of models already called is wall-clock state
only (02-evaluation-discipline rule 5 allows the wall-clock fallback to differ, and it is logged).
"""
from __future__ import annotations

import time

DEFAULTS = {
    "total_s": 2700.0,             # bundle time from solution.py import (900 s headroom vs 3,600 s)
    "weights": {                   # relative per-batch cost at cap 4,096 (RUN-S-050)
        "Qwen/Qwen3.5-4B": 1.0,
        "Skywork/Skywork-OR1-Math-7B": 1.0,
        "allenai/Olmo-3-7B-Think": 1.5,
        "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B": 1.5,
    },
    "step_a": {                    # prior seconds per decode step at batch 0 (RTX PRO 6000, conservative)
        "Qwen/Qwen3.5-4B": 0.03,
        "Skywork/Skywork-OR1-Math-7B": 0.03,
        "allenai/Olmo-3-7B-Think": 0.05,
        "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B": 0.05,
    },
    "step_a_default": 0.05,
    "step_b": 0.001,               # prior seconds per decode step per sequence in the batch
    "est_margin": 1.1,             # multiplier on every batch-time estimate
    "forced_base_s": 10.0,         # forced-answer reserve: base + per_seq x generated sequences
    "forced_per_seq_s": 0.5,
    "max_seqs": 48,                # generation batch cap (sequences), rounded down to a multiple of K
    "b1_min_left_s": 120.0,        # skip the B1 prefill phase when less than this is left of the share
}


def cfg_value(cfg: dict | None, key: str):
    if cfg and key in cfg:
        return cfg[key]
    return DEFAULTS[key]


class GlobalBudget:
    """share = remaining x w_m / (w_m + sum of w over small models not yet called)."""

    def __init__(self, total_s: float, start: float, weights: dict, clock=time.time):
        self.total_s = float(total_s)
        self.start = float(start)
        self.weights = dict(weights)
        self.clock = clock
        self.seen: list[str] = []

    @property
    def end(self) -> float:
        return self.start + self.total_s

    def remaining(self) -> float:
        return max(0.0, self.end - self.clock())

    def call_deadline(self, model_id: str) -> tuple[float, dict]:
        now = self.clock()
        remaining = max(0.0, self.end - now)
        w = float(self.weights.get(model_id, 1.0))
        others = sum(float(v) for m, v in self.weights.items() if m not in self.seen and m != model_id)
        share = remaining * w / (w + others) if (w + others) > 0 else remaining
        if model_id not in self.seen:
            self.seen.append(model_id)
        info = {"elapsed_s": round(now - self.start, 1), "remaining_s": round(remaining, 1),
                "share_s": round(share, 1), "weight": w, "weight_others": others,
                "n_seen": len(self.seen)}
        return now + share, info


def step_prior(model_id: str, n_seqs: int, cfg: dict | None = None) -> float:
    a = cfg_value(cfg, "step_a").get(model_id, cfg_value(cfg, "step_a_default"))
    return float(a) + float(cfg_value(cfg, "step_b")) * max(1, int(n_seqs))


def est_batch_s(model_id: str, n_seqs: int, cap: int, scale: float, cfg: dict | None = None) -> float:
    """Expected seconds for one generate batch of n_seqs sequences that runs to the cap."""
    return float(cap) * step_prior(model_id, n_seqs, cfg) * max(1e-6, float(scale)) * float(cfg_value(cfg, "est_margin"))


def forced_reserve_s(n_seqs: int, cfg: dict | None = None) -> float:
    return float(cfg_value(cfg, "forced_base_s")) + float(cfg_value(cfg, "forced_per_seq_s")) * max(0, int(n_seqs))


def round_to_k(n: int, K: int) -> int:
    """Largest multiple of K that is <= n (0 if n < K)."""
    K = max(1, int(K))
    return (max(0, int(n)) // K) * K


def plan_batch(model_id: str, want: int, K: int, cap: int, now: float, deadline: float, done_seqs: int,
               scale: float, cfg: dict | None = None) -> int:
    """Largest multiple of K, at most `want`, whose batch plus the forced reserve fits before the
    deadline; 0 when not even K sequences fit."""
    b = round_to_k(want, K)
    while b >= max(1, K):
        if now + est_batch_s(model_id, b, cap, scale, cfg) + forced_reserve_s(done_seqs + b, cfg) <= deadline:
            return b
        b -= max(1, K)
    return 0
