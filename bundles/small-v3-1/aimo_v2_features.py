"""E1 trace features and Submission-2 arm scores (prereg-sub2 §3). **Agent: Siddhant's agent**.

Pure Python (stdlib + math only). The SAME file is used by the train builder
(`SIDDHANT_WORK/tools/build_train_e1_features.py`), the lab sampler and builder
(`lab_core.py`, `build_lab_features.py`) and the bundle (copied byte-identically as
`aimo_v2_features.py`), so train, lab and eval features come from one definition.

Answer parsing is done by the caller with `runtime.parse_answer` (the caller passes
`answer_at_cap`), so this module never imports the runtime.

E1 = K_EVAL samples x CAP_EVAL new tokens at the label decoding, forced answer at the cap.
Per-sample primitives (prereg §3.2): n_gen, finished_within_cap, answer_at_cap, wait_count,
wait_rate, tail_lp, ans_conf. Case features (§3.3): agree, modal, wait, ansminp, tailconf.
Arms (§3.5): X-ansminp, X-wait, RA, AGT, B1- ("higher score -> robust").
"""
from __future__ import annotations

import math
import re

K_EVAL = 4
CAP_EVAL = 4096
TAIL_N = 512
WAIT_RE = re.compile(r"\bwait\b", re.I)
_ANSWER_TAG = re.compile(r"ANSWER:")
TRACE_FEATURES = ("wait", "ansminp", "tailconf")
ARMS = ("X-ansminp", "X-wait", "RA", "AGT", "B1-")
SIGNS = {"X-ansminp": 1, "X-wait": -1, "RA": 1, "AGT": 1, "B1-": -1}


def _isfinite(x) -> bool:
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


# --------------------------------------------------------------------------- token helpers
# Byte-for-byte the logic of oracle_core.token_index_at_char / answer_token_span and
# runtime.tail_window (parity is unit-tested in SIDDHANT_WORK/tests/test_features_v2.py).

def token_index_at_char(decode, toks, char_pos: int) -> int:
    toks = list(toks)
    if not toks or len(decode(toks)) <= char_pos:
        return len(toks)
    lo, hi = 1, len(toks)
    while lo < hi:
        mid = (lo + hi) // 2
        if len(decode(toks[:mid])) > char_pos:
            hi = mid
        else:
            lo = mid + 1
    return lo - 1


def answer_token_span(decode, toks):
    """[s, e) of the final-answer tokens of a finished trace, or None (see oracle_core)."""
    toks = list(toks)
    text = decode(toks)
    base = text.rindex("</think>") + len("</think>") if "</think>" in text else 0
    post = text[base:]
    tags = list(_ANSWER_TAG.finditer(post))
    if tags:
        start = base + tags[-1].end()
    else:
        b = post.rfind("\\boxed")
        if b < 0:
            return None
        start = base + b
    while start < len(text) and text[start] in " \t":
        start += 1
    if start >= len(text):
        return None
    s = token_index_at_char(decode, toks, start)
    if s >= len(toks):
        return None
    e = s + 1
    while e < len(toks) and "\n" not in decode([toks[e]]):
        e += 1
    return s, e


def tail_window(gen_ids, think_close_ids, n: int = TAIL_N) -> tuple[int, int]:
    gen_ids, pat = list(gen_ids), list(think_close_ids)
    end = len(gen_ids)
    if pat:
        for j in range(len(gen_ids) - len(pat), -1, -1):
            if gen_ids[j:j + len(pat)] == pat:
                end = j
                break
    return max(0, end - n), end


# --------------------------------------------------------------------------- per-sample

def sample_primitives(gen_ids, lps, finished: bool, answer_at_cap, decode, close_ids,
                      forced_logconf=None, cap: int = CAP_EVAL, wait_count=None) -> dict:
    """Prereg §3.2 primitives for one sample.

    gen_ids / lps: generated ids (prompt excluded, trailing stop stripped) and their raw
    sampled-token log-probs (None/NaN allowed); may be longer than `cap` (train traces).
    finished: the sample ended on a stop token. finished_within_cap = finished and len <= cap.
    answer_at_cap: natural answer if finished within cap, else the forced answer at `cap`.
    wait_count: optional precomputed count of WAIT_RE on decode(gen_ids[:cap]) (else computed)."""
    g = list(gen_ids)
    lp = [float("nan") if v is None else float(v) for v in lps]
    fin = bool(finished) and len(g) <= cap
    g_c, lp_c = g[:cap], lp[:cap]
    n_gen = len(g_c)
    if wait_count is None:
        wait_count = len(WAIT_RE.findall(decode(g_c))) if g_c else 0
    a, b = tail_window(g_c, close_ids, TAIL_N)
    tail = [v for v in lp_c[a:b] if math.isfinite(v)]
    ans_conf = float("nan")
    if fin:
        span = answer_token_span(decode, g)
        if span is not None:
            vals = [v for v in lp[span[0]:span[1]] if math.isfinite(v)]
            if vals:
                ans_conf = math.exp(min(vals))
    elif _isfinite(forced_logconf):
        ans_conf = math.exp(forced_logconf)
    return {"n_gen": n_gen, "finished_within_cap": fin, "answer_at_cap": answer_at_cap,
            "wait_count": int(wait_count), "wait_rate": wait_count / max(1e-9, n_gen / 1000.0),
            "tail_lp": (sum(tail) / len(tail)) if tail else float("nan"), "ans_conf": ans_conf}


# --------------------------------------------------------------------------- per-case

def agreement(answers) -> tuple:
    """Same rule as runtime.agreement: None never matches; ties -> first seen; all-None -> (None, 0)."""
    answers = list(answers)
    if not answers:
        return None, 0.0
    counts: dict = {}
    for a in answers:
        if a is not None:
            counts[a] = counts.get(a, 0) + 1
    if not counts:
        return None, 0.0
    best = max(counts.values())
    modal = next(a for a in answers if a is not None and counts[a] == best)
    return modal, best / len(answers)


def _nanmean(vals) -> float:
    v = [x for x in vals if _isfinite(x)]
    return sum(v) / len(v) if v else float("nan")


def case_features(samples: list[dict]) -> dict:
    """Prereg §3.3 from the K primitives (in sample order)."""
    modal, agree = agreement([s["answer_at_cap"] for s in samples])
    m = [s for s in samples if modal is not None and s["answer_at_cap"] == modal]
    return {"agree": agree, "modal": modal,
            "wait": (sum(s["wait_rate"] for s in samples) / len(samples)) if samples else float("nan"),
            "ansminp": _nanmean([s["ans_conf"] for s in m]),
            "tailconf": _nanmean([s["tail_lp"] for s in m]),
            "n_samples": len(samples),
            "n_finished_within_cap": sum(bool(s["finished_within_cap"]) for s in samples)}


# --------------------------------------------------------------------------- scores

def zscore(x, mean, std) -> float:
    """(x - mean) / std; NaN feature or std <= 0 -> 0."""
    if not _isfinite(x) or not _isfinite(mean) or not _isfinite(std) or std <= 0:
        return 0.0
    return (x - mean) / std


def phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def z_feats(feats: dict, norm_m: dict) -> dict:
    """norm_m: {feature: {"mean": .., "std": ..}} for one model."""
    return {f: zscore(feats.get(f), norm_m[f]["mean"], norm_m[f]["std"]) for f in TRACE_FEATURES}


def arm_score(arm: str, feats: dict, z: dict, b1_centred=None) -> float:
    """Prereg §3.5. z = z_feats(...); b1_centred = centred z(min20) for B1- (else ignored)."""
    if arm == "X-ansminp":
        return z["ansminp"]
    if arm == "X-wait":
        return -z["wait"]
    if arm == "RA":
        return 0.5 * (phi(-z["wait"]) + phi(z["ansminp"]))
    if arm == "AGT":
        return float(feats["agree"]) + (1.0 / K_EVAL) * max(-1.0, min(1.0, z["tailconf"]))
    if arm == "B1-":
        return -float(b1_centred) if _isfinite(b1_centred) else float("nan")
    raise KeyError(arm)


def predict(score, tau) -> bool:
    """Robust iff score >= tau. A non-finite score is a feature error -> True (the bundle's
    documented fallback constant)."""
    if not _isfinite(score):
        return True
    return bool(score >= tau)
