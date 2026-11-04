"""Submission-3 ensemble arms on top of the E1 features (prereg-sub3 §2-3, §7). **Agent: Siddhant's agent**.

Pure Python (stdlib + math). The SAME file scores the train table (`tools/train_e3_eval.py`) and runs
in the bundle (copied byte-identically as `aimo_v3_features.py`), so train and eval scores come from
one definition. Trace z-scores and RA come from features_v2 (`aimo_v2_features` in the bundle).

Members ("higher -> robust", each in [0, 1]):
    m_wait = Phi(-z(wait))            m_ans = Phi(z(ansminp))
    m_agt  = (AGT + 0.25) / 1.5       AGT = agree + 0.25 * clip(z(tailconf), -1, 1)
    m_b1   = Phi(-c)                  c = z_m(min20) - mean over the 4 small models of z(min20)
Arms: E-RB = mean(wait, ans, b1); E-RAB = mean(wait, ans, agt, b1); E-RA = mean(wait, ans, agt).
Per-case degradation (§7): full arm -> RA (B1 missing) -> True (trace features missing).
"""
from __future__ import annotations

import math

try:  # bundle layout
    import aimo_v2_features as fv
except ImportError:  # repo layout (SIDDHANT_WORK/v2 on sys.path)
    import features_v2 as fv

SMALL_MODELS = (
    "Qwen/Qwen3.5-4B",
    "Skywork/Skywork-OR1-Math-7B",
    "allenai/Olmo-3-7B-Think",
    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
)
ARMS = ("E-RB", "E-RAB", "E-RA")
MEMBERS = {
    "E-RB": ("wait", "ans", "b1"),
    "E-RAB": ("wait", "ans", "agt", "b1"),
    "E-RA": ("wait", "ans", "agt"),
}


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def b1_z(min20, ref: dict) -> float:
    """z of min20 against the model's ref100 mean/std; NaN when min20 or the stats are unusable."""
    mu, sd = ref.get("mean"), ref.get("std")
    if not _finite(min20) or not _finite(mu) or not _finite(sd) or sd <= 0:
        return float("nan")
    return (float(min20) - float(mu)) / float(sd)


def b1_centred(z_by_model: dict, model_id: str) -> float:
    """c_m = z_m - mean over the 4 small models; NaN unless all 4 z values are finite."""
    vals = [z_by_model.get(m) for m in SMALL_MODELS]
    if model_id not in SMALL_MODELS or not all(_finite(v) for v in vals):
        return float("nan")
    return float(z_by_model[model_id]) - sum(float(v) for v in vals) / len(vals)


def members(feats: dict, z: dict, b1c) -> dict:
    """Member scores in [0, 1]; a member is NaN when its input is missing."""
    agree = feats.get("agree") if feats else None
    out = {
        "wait": fv.phi(-z["wait"]),
        "ans": fv.phi(z["ansminp"]),
        "agt": float("nan"),
        "b1": fv.phi(-float(b1c)) if _finite(b1c) else float("nan"),
    }
    if _finite(agree):
        out["agt"] = (float(agree) + 0.25 * max(-1.0, min(1.0, z["tailconf"])) + 0.25) / 1.5
    return out


def ensemble_score(arm: str, feats: dict, z: dict, b1c) -> float:
    """Equal-weight mean of the arm's members; NaN if any member is missing."""
    m = members(feats, z, b1c)
    vals = [m[k] for k in MEMBERS[arm]]
    if not all(_finite(v) for v in vals):
        return float("nan")
    return sum(vals) / len(vals)


def decide(arm: str, feats, norm_m: dict, b1c, tau_arm: float, tau_ra: float) -> dict:
    """Per-case decision with the §7 degradation. Returns pred, score, path and the members."""
    if not feats:
        return {"pred": True, "score": None, "path": "fallback_true", "members": None}
    z = fv.z_feats(feats, norm_m)
    mem = members(feats, z, b1c)
    if arm == "RA":
        s = fv.arm_score("RA", feats, z)
        return {"pred": bool(fv.predict(s, tau_ra)), "score": s, "path": "RA", "members": mem, "z": z}
    s = ensemble_score(arm, feats, z, b1c)
    if _finite(s):
        return {"pred": bool(s >= float(tau_arm)), "score": s, "path": arm, "members": mem, "z": z}
    s = fv.arm_score("RA", feats, z)
    if _finite(s):
        return {"pred": bool(s >= float(tau_ra)), "score": s, "path": "RA", "members": mem, "z": z}
    return {"pred": True, "score": None, "path": "fallback_true", "members": mem, "z": z}
