#!/usr/bin/env python3
"""Apply the frozen Submission-1 ladder (prereg §6 D1/D2/D3, §7 L1-L5, amendments A1/A3) mechanically.

Siddhant's agent. Reads SIDDHANT_WORK/experiments/PREREG-EVAL-2026-10-10/summary.json (written by
prereg_eval.py) and the RUN-S-012 HF eval-stack timing, writes
SIDDHANT_WORK/experiments/SUB1-DECISION/decision.json. Nothing here looks at Codabench val.

Feasibility (§7, A3, provisional until the bundle preflight): for each small model, the largest
K in {8, 6, 4} with K * cap / tok_s <= 0.6 * 150 s, tok_s = aggregate HF decode throughput at the
largest measured batch. "Feasible" = K >= 4 for every model.

  uv run python SIDDHANT_WORK/tools/decide_submission.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "SIDDHANT_WORK"
SUMMARY = WORK / "experiments" / "PREREG-EVAL-2026-10-10" / "summary.json"
HF_TIMING = WORK / "features" / "oracle_v1" / "hf_timing.json"
OUT = WORK / "experiments" / "SUB1-DECISION" / "decision.json"
BUDGET_S = 0.6 * 150.0
K_CANDIDATES = (8, 6, 4)


def feasibility(hf_timing: list[dict], cap: int) -> dict:
    per_model = {}
    for entry in hf_timing:
        best = max(entry["configs"], key=lambda c: c["batch"])
        tok_s = float(best["tok_s"])
        ks = [k for k in K_CANDIDATES if k * cap / tok_s <= BUDGET_S]
        per_model[entry["model_id"]] = {
            "tok_s": tok_s, "batch": best["batch"], "gpu": entry.get("gpu"),
            "K": max(ks) if ks else None,
            "seconds_per_case_at_K": {k: round(k * cap / tok_s, 1) for k in K_CANDIDATES},
        }
    return {"cap": cap, "feasible": all(v["K"] is not None for v in per_model.values()),
            "per_model": per_model, "provisional": True,
            "rule": f"largest K in {K_CANDIDATES} with K*cap/tok_s <= {BUDGET_S:.0f} s (A100 HF batch-64 lower bound)"}


def decide(arms: dict, feas8: dict, feas4: dict) -> dict:
    def passed(name):
        return bool(arms.get(name, {}).get("gate_passed"))

    def soft(name):
        s = arms.get(name, {}).get("soft") or {}
        return bool(s.get("passed"))

    trail = []
    c8, c4, tie = passed("C8"), passed("C4"), passed("C8-tie")
    f8, f4 = feas8["feasible"], feas4["feasible"]
    trail.append(f"C8 pass={c8}, C4 pass={c4}, C8-tie pass={tie}; feasible cap8k={f8}, cap4k={f4}")

    # D rules (§6)
    if (c8 and f8) or (c4 and f4):
        d_rule = "D1"
    elif c8 and not f8 and not (c4 and f4):
        d_rule = "D2"
    elif not c8 and not c4:
        d_rule = "D3"
    else:
        d_rule = "none (C8 fails, C4 passes but is infeasible; the ladder continues at L3)"
    trail.append(f"decision rule {d_rule}")

    choice = None
    if c8 and f8:
        choice = {"ladder_level": "L1", "mode": "agreement", "arm": "C8", "cap": 8192}
    elif tie and not c8 and f8:
        choice = {"ladder_level": "L1", "mode": "agreement", "arm": "C8-tie", "cap": 8192}
    elif c4 and f4:
        choice = {"ladder_level": "L2", "mode": "agreement", "arm": "C4", "cap": 4096}
    if choice is None:
        b_pass = [n for n in ("B1+", "B1-", "B2+", "B2-") if passed(n)]
        if b_pass:
            best = min(b_pass, key=lambda n: (arms[n]["perm_p_holm"], -arms[n]["pb_acc"]))
            choice = {"ladder_level": "L3", "mode": "prefill", "arm": best, "cap": None}
        trail.append(f"B arms passing after Holm: {b_pass or 'none'}")
    if choice is None:
        soft_arm = "C8" if f8 else ("C4" if f4 else None)
        if soft_arm and soft(soft_arm):
            choice = {"ladder_level": "L4", "mode": "agreement", "arm": soft_arm,
                      "cap": 8192 if soft_arm == "C8" else 4096,
                      "label": "soft ship: gate not passed, underpowered (34 rows)"}
        trail.append(f"L4 soft check on {soft_arm}: "
                     f"{(arms.get(soft_arm, {}).get('soft') or {}) if soft_arm else 'no feasible agreement cap'}")
    if choice is None:
        choice = {"ladder_level": "L5", "mode": "constant", "arm": "always-true", "cap": None,
                  "label": "constant fallback; the user decides whether it is worth an upload"}
    choice["d_rule"] = d_rule
    choice["trail"] = trail
    return choice


def main() -> int:
    if not SUMMARY.exists():
        raise SystemExit(f"missing {SUMMARY}; run prereg_eval.py first")
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    arms = summary["arms"]
    missing = {"C8", "C4", "C8-tie", "B1+", "B1-", "B2+", "B2-"} - set(arms)
    if missing:
        raise SystemExit(f"summary lacks ladder arms {sorted(missing)}")
    hf = json.loads(HF_TIMING.read_text(encoding="utf-8"))
    feas8, feas4 = feasibility(hf, 8192), feasibility(hf, 4096)
    choice = decide(arms, feas8, feas4)
    arm = arms.get(choice["arm"], {})
    k_per_model = None
    if choice["mode"] == "agreement":
        feas = feas8 if choice["cap"] == 8192 else feas4
        k_per_model = {m: v["K"] for m, v in feas["per_model"].items()}
    decision = {
        "created": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "agent": "Siddhant's agent",
        "prereg_sha256": summary["prereg_sha256"],
        **{k: v for k, v in choice.items() if k != "trail"},
        "trail": choice["trail"],
        "sign": arm.get("sign"),
        "tau_full": arm.get("tau_full"),
        "tau_other_K": arm.get("bundle_tau_other_K"),
        "k_per_model_provisional": k_per_model,
        "evidence_run": arm.get("run"),
        "underpowered": True,
        "wpa": "not estimable (0 small within-problem pairs)",
        "batch_invariant": True,
        "batch_invariance_note": ("every registered arm is a per-case score with one global threshold; z-score and "
                                  "centring stats must be shipped constants (never computed on the eval batch)"),
        "feasibility": {"cap8k": feas8, "cap4k": feas4},
        "gate_table": {n: {"run": a["run"], "pb_acc": a["pb_acc"], "perm_p": a["perm_p"],
                           "perm_p_holm": a["perm_p_holm"], "gate_passed": a["gate_passed"],
                           "soft": a.get("soft")} for n, a in arms.items()},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps({k: decision[k] for k in ("ladder_level", "mode", "arm", "cap", "d_rule", "tau_full",
                                               "k_per_model_provisional")}, indent=2))
    for line in choice["trail"]:
        print("  " + line)
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
