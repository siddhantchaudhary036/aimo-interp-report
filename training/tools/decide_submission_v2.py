#!/usr/bin/env python3
"""Apply the frozen Submission-2 decision rule (prereg-sub2 §8, G1/G2/G3) mechanically.

**Agent: Siddhant's agent** (workflow wf_bcbbc4157bedbf64, step analysis-loop). CPU, $0.
Inputs: `experiments/LAB-V1-EVAL/summary.json` (lab_eval.py), `experiments/PREREG-SUB2/constants.json`
(frozen tau, normalizers, train metrics, G2 order) and the frozen HEDGE input (= yes, prereg §1;
the strategy memo line is checked and reported, but later memo edits cannot change it).
Writes `SIDDHANT_WORK/experiments/SUB2-DECISION/decision.json`. Never reads Codabench val.

  .venv\\Scripts\\python.exe SIDDHANT_WORK/tools/decide_submission_v2.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
ROOT = WORK.parent
sys.path.insert(0, str(WORK / "tools"))
import lab_eval as le  # noqa: E402

RANK = le.RANK
SUMMARY = WORK / "experiments" / "LAB-V1-EVAL" / "summary.json"
OUT = WORK / "experiments" / "SUB2-DECISION" / "decision.json"
MEMO = ROOT / ".agents" / "tasks" / "small-v2" / "strategy.md"
HEDGE_FROZEN = True  # prereg-sub2 §1: "Frozen G2 input: HEDGE = yes."
REG_ORDER = le.REG_ORDER
G1_LABEL = "lab-confirmed: within-problem, n_pairs = {n}"
G2_LABEL = "HEDGE: between-problem evidence only; within-problem discrimination not confirmed"


def g2_candidates(train: dict) -> list[str]:
    """§8 G2 list: train LOFO pb-acc desc (ties |d| < 1e-9 -> registration order), floor cb-pb-acc > 0.50 and AUROC > 0.50."""
    elig = [a for a in REG_ORDER if train[a]["class_balanced_pb_acc"] > 0.50 and (train[a]["auroc"] or 0) > 0.50]
    return sorted(elig, key=lambda a: (-round(train[a][RANK], 9), REG_ORDER.index(a)))


def contradicted(a: dict, informative: bool) -> list[str]:
    """§8 (a)-(c); returns the reasons (empty = not contradicted)."""
    why = []
    if a["n_pairs"] >= le.MIN_PAIRS and ((a["wpa"] is not None and a["wpa"] < 0.50) or (a["auroc"] is not None and a["auroc"] < 0.50)):
        why.append(f"(a) n_pairs {a['n_pairs']} >= 8 and lab WPA {a['wpa']} / AUROC {a['auroc']} < 0.50")
    if informative and a["evaluated"] and a["class_balanced_pb_acc"] is not None and a["class_balanced_pb_acc"] < 0.45:
        why.append(f"(b) lab informative and lab cb-pb-acc {a['class_balanced_pb_acc']:.3f} < 0.45")
    if informative and not a["evaluated"]:
        why.append("(c) lab informative and the arm was not evaluated on it")
    return why


def decide(arms: dict, informative: bool, train: dict, hedge: bool) -> dict:
    trail, skipped = [], {}
    passers = [a for a in REG_ORDER if arms[a]["gate_passed"]]
    trail.append(f"G1: arms passing §7 = {passers or 'none'}")
    if passers:
        best = min(passers, key=lambda a: (arms[a]["wp_p_holm"], -(arms[a]["wpa"] or 0), -train[a][RANK], REG_ORDER.index(a)))
        return {"rung": "G1", "arm": best, "label": G1_LABEL.format(n=arms[best]["n_pairs"]), "trail": trail, "skipped": skipped}
    for a in REG_ORDER:
        skipped[a] = {"G1": arms[a]["gate_reasons"]}
    if hedge:
        cands = g2_candidates(train)
        trail.append(f"G2 (HEDGE = yes): candidate list {cands}; lab informative = {informative}")
        for a in REG_ORDER:
            if a not in cands:
                skipped[a]["G2"] = [f"eligibility floor: train cb-pb-acc {train[a]['class_balanced_pb_acc']:.3f}, "
                                    f"AUROC {train[a]['auroc']} (need both > 0.50)"]
        for a in cands:
            why = contradicted(arms[a], informative)
            if not why:
                trail.append(f"G2: {a} not contradicted by the lab -> ship")
                return {"rung": "G2", "arm": a, "label": G2_LABEL, "trail": trail, "skipped": skipped, "candidates": cands}
            skipped[a]["G2"] = why
            trail.append(f"G2: {a} contradicted: {why}")
    else:
        trail.append("G2 not available (HEDGE = no)")
    trail.append("G3: no candidate survives -> no new zip; small-v1 (always-true) stays the Small entry")
    return {"rung": "G3", "arm": None, "label": "no bundle", "trail": trail, "skipped": skipped}


def memo_hedge_line() -> str | None:
    if not MEMO.exists():
        return None
    for line in MEMO.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("HEDGE:"):
            return line.strip()
    return None


def main() -> int:
    le.cvb.c.setup_io()
    prereg_sha = le.check_prereg()
    pins = le.check_pins()
    if not SUMMARY.exists():
        raise SystemExit(f"missing {SUMMARY}; run lab_eval.py first")
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    consts = json.loads(le.CONSTANTS.read_text(encoding="utf-8"))
    if summary["prereg_sha256"] != prereg_sha or consts["prereg_frozen_sha256"] != prereg_sha:
        raise SystemExit("summary / constants built against another prereg snapshot; refusing")
    train = consts["train"]
    order = g2_candidates(train)
    if order != consts["g2_candidate_order"]:
        raise SystemExit(f"G2 order {order} != frozen constants order {consts['g2_candidate_order']}; refusing")
    memo = memo_hedge_line()
    choice = decide(summary["arms"], summary["informative"], train, HEDGE_FROZEN)
    arm = choice["arm"]
    norms = consts["normalizers"]
    used = None
    if arm in ("X-ansminp", "X-wait", "RA", "AGT"):
        need = {"X-ansminp": ["ansminp"], "X-wait": ["wait"], "RA": ["wait", "ansminp"], "AGT": ["tailconf"]}[arm]
        used = {m: {f: {"mean": v[f]["mean"], "std": v[f]["std"]} for f in need} for m, v in norms["trace"].items()}
    elif arm == "B1-":
        used = {m: {"min20": {"mean": v["mean"], "std": v["std"]}} for m, v in norms["b1_min20"].items()}
    decision = {
        "created": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), "agent": le.AGENT,
        "prereg_sha256": prereg_sha, "constants_sha256": pins["experiments/PREREG-SUB2/constants.json"],
        "rung": choice["rung"], "arm": arm, "label": choice["label"],
        "mode": None if arm is None else ("prefill" if arm == "B1-" else "trace"),
        "sign": consts["signs"].get(arm) if arm else None,
        "tau": consts["tau"].get(arm) if arm else None,
        "predict_rule": None if arm is None else "robust iff S >= tau (one global tau, all 4 models); non-finite S or any feature error -> True",
        "normalizers_used": used, "normalizers_source": "experiments/PREREG-SUB2/constants.json (normalizers; prereg §3.4)",
        "e1": {"k_eval": consts["k_eval"], "cap_eval": consts["cap_eval"], "tail_n": consts["tail_n"]},
        "hedge_frozen": "yes", "memo_hedge_line": memo,
        "lab": {k: summary[k] for k in ("n_rows", "n_labelled", "n_robust", "n_nonrobust", "n_pairs", "n_mixed_problems",
                                        "mixed_label_problem_rate", "informative", "underpowered", "b1_evaluated")},
        "g2_candidate_order": order, "candidates": choice.get("candidates"),
        "trail": choice["trail"], "skipped": choice["skipped"],
        "train_evidence": {a: {RANK: train[a][RANK], "class_balanced_pb_acc": train[a]["class_balanced_pb_acc"],
                               "auroc": train[a]["auroc"], "auroc_ci": train[a]["auroc_ci"],
                               "permutation_p_holm": train[a]["permutation_p_holm"], "run": train[a]["run_id"]} for a in REG_ORDER},
        "lab_evidence": {a: {k: summary["arms"][a][k] for k in ("run", "evaluated", "pb_acc", "accuracy", "class_balanced_pb_acc",
                                                                 "predicted_true_share", "wpa", "n_pairs", "auroc", "gate_passed")}
                         for a in REG_ORDER},
        "batch_invariant": True,
        "note": "val score never changes the arm, tau or rung (prereg §8)",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(decision, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps({k: decision[k] for k in ("rung", "arm", "sign", "tau", "mode", "label")}, indent=2))
    for line in choice["trail"]:
        print("  " + line)
    print(f"memo HEDGE line: {memo!r}")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
