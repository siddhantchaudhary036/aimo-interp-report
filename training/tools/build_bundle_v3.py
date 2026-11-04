#!/usr/bin/env python3
"""Assemble a Sub3-family bundle from the shared modules + frozen constants. **Agent: Siddhant's agent**.

CPU, $0, no metrics. Copies the runtime / feature / sampler / budget modules byte-identically under
their bundle names and writes config.json from frozen constants, so nothing is copied by hand.
`solution.py` is written separately and is not touched here.

Variants:
  small-v3    arm from experiments/SUB3-DECISION/decision.json (E-RB) + PREREG-SUB3 constants
  small-v3-1  arm RA with the frozen prereg-sub2 tau and trace normalizers (REC-S-057); writes
              experiments/SUB3-1-DECISION/decision.json

  .venv\\Scripts\\python.exe SIDDHANT_WORK/tools/build_bundle_v3.py [--variant small-v3-1]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "v2"))
sys.path.insert(0, str(WORK / "v3"))
import budget_v3 as bg  # noqa: E402
import features_v3 as fv3  # noqa: E402

CONSTANTS = WORK / "experiments" / "PREREG-SUB3" / "constants.json"
DECISION = WORK / "experiments" / "SUB3-DECISION" / "decision.json"
SUB2_CONSTANTS = WORK / "experiments" / "PREREG-SUB2" / "constants.json"
SUB31_DECISION = WORK / "experiments" / "SUB3-1-DECISION" / "decision.json"
MODULES = {
    "aimo_v1_runtime.py": WORK / "v1" / "runtime.py",
    "aimo_v2_features.py": WORK / "v2" / "features_v2.py",
    "aimo_v2_sampler.py": WORK / "v2" / "sampler_v2.py",
    "aimo_v3_features.py": WORK / "v3" / "features_v3.py",
    "aimo_v3_sampler.py": WORK / "v3" / "sampler_v3.py",
    "aimo_v3_budget.py": WORK / "v3" / "budget_v3.py",
}
RA_LABEL = ("HEDGE: RA (small-v2 rule) + global budget; between-problem train evidence only; "
            "chosen after small-v3's val result (RUN-S-055), not new evidence")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy_modules(bundle: Path) -> dict:
    bundle.mkdir(parents=True, exist_ok=True)
    for name, src in MODULES.items():
        shutil.copyfile(src, bundle / name)
    return {name: sha(bundle / name) for name in MODULES}


def build_v3() -> dict:
    consts = json.loads(CONSTANTS.read_text(encoding="utf-8"))
    dec = json.loads(DECISION.read_text(encoding="utf-8"))
    if dec["constants_sha256"] != sha(CONSTANTS):
        raise SystemExit("decision.json does not match constants.json")
    bundle = WORK / "bundles" / "small-v3"
    mods = copy_modules(bundle)
    arm = dec["arm"]
    return bundle, {
        "name": "small-v3", "track": "small", "mode": "trace", "arm": arm,
        "members": consts["members"].get(arm, ["wait", "ans"]), "sign": 1,
        "tau": float(dec["tau"]), "tau_ra": float(dec["tau_ra"]), "label": dec["label"],
        "decision": "SIDDHANT_WORK/experiments/SUB3-DECISION/decision.json", "decision_rule": dec["rule"],
        "decision_run_ids": dec["run_ids"], "prereg_sha256": dec["prereg_sha256"],
        "prereg_sub2_sha256": consts["prereg_sub2_frozen_sha256"], "constants_sha256": sha(CONSTANTS),
        "k_eval": int(consts["k_eval"]), "cap_eval": int(consts["cap_eval"]),
        "small_models": list(fv3.SMALL_MODELS), "normalizers": consts["normalizers"],
        "budget": dict(bg.DEFAULTS), "min_call_s": 30.0, "modules_sha256": mods, "fallback_constant": True,
    }


def build_v3_1() -> dict:
    sub2 = json.loads(SUB2_CONSTANTS.read_text(encoding="utf-8"))
    tau = float(sub2["tau"]["RA"])
    dec = {"schema": "sub3-1 decision v1", "created": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
           "agent": "Siddhant's agent", "recipe": "REC-S-057", "arm": "RA", "tau": tau, "sign": 1,
           "mode": "trace", "label": RA_LABEL,
           "rule": "prereg-sub3 §5.4 fallback form (RA + global budget), chosen after RUN-S-055 dropped B1",
           "constants": "SIDDHANT_WORK/experiments/PREREG-SUB2/constants.json",
           "constants_sha256": sha(SUB2_CONSTANTS), "prereg_sub2_sha256": sub2["prereg_frozen_sha256"],
           "evidence": {"train": "RUN-S-036 (LOFO pb-acc 0.798, between-problem only)",
                        "val_small_v2": "RUN-S-050 9/14", "val_small_v3": "RUN-S-055 7/14 (B1 flips)"}}
    SUB31_DECISION.parent.mkdir(parents=True, exist_ok=True)
    SUB31_DECISION.write_text(json.dumps(dec, indent=2) + "\n", encoding="utf-8", newline="\n")
    bundle = WORK / "bundles" / "small-v3-1"
    mods = copy_modules(bundle)
    return bundle, {
        "name": "small-v3-1", "track": "small", "mode": "trace", "arm": "RA", "members": ["wait", "ans"],
        "sign": 1, "tau": tau, "label": RA_LABEL,
        "decision": "SIDDHANT_WORK/experiments/SUB3-1-DECISION/decision.json", "decision_rule": dec["rule"],
        "prereg_sub2_sha256": sub2["prereg_frozen_sha256"], "constants_sha256": sha(SUB2_CONSTANTS),
        "k_eval": int(sub2["k_eval"]), "cap_eval": int(sub2["cap_eval"]),
        "small_models": list(fv3.SMALL_MODELS), "normalizers": {"trace": sub2["normalizers"]["trace"]},
        "budget": dict(bg.DEFAULTS), "min_call_s": 30.0, "modules_sha256": mods, "fallback_constant": True,
    }


V4_CONSTANTS = WORK / "experiments" / "V4-FINAL" / "constants.json"
V4_DECISION = WORK / "experiments" / "V4-FINAL" / "decision.json"
V4_LABEL = ("HEDGE: RA (small-v2 rule) with normalizers and tau refit on train-main-v2 + Meghna's clean lab "
            "(prereg-v4 A1); between-problem evidence; T5 rejected by the per-model offset check")


def build_v4() -> tuple:
    """small-v4 = small-v3-1's code (RA + global budget) with the prereg-v4 A1 refit constants."""
    consts = json.loads(V4_CONSTANTS.read_text(encoding="utf-8"))
    dec = json.loads(V4_DECISION.read_text(encoding="utf-8"))
    if dec["constants_sha256"] != sha(V4_CONSTANTS) or dec["ship"] != "RA-refit":
        raise SystemExit("V4-FINAL decision.json does not match constants.json / ship RA-refit")
    bundle = WORK / "bundles" / "small-v4"
    for stale in ("aimo_v4_features.py", "aimo_v4_sampler.py"):
        if (bundle / stale).exists():
            (bundle / stale).unlink()
    mods = copy_modules(bundle)
    src = (WORK / "bundles" / "small-v3-1" / "solution.py").read_text(encoding="utf-8")
    head = src.index("\n", src.index('"""')) + 1
    sol = ('"""Small-track submission `small-v4`: small-v3-1 (RA + global budget) with constants refit on train-main-v2\n'
           "plus Meghna's clean lab (prereg-v4 amendment A1; experiments/V4-FINAL). The code below is small-v3-1's.\n\n"
           + src[head:]).replace('TAG = "[small-v3-1]"', 'TAG = "[small-v4]"')
    assert 'TAG = "[small-v4]"' in sol
    (bundle / "solution.py").write_text(sol, encoding="utf-8", newline="\n")
    return bundle, {
        "name": "small-v4", "track": "small", "mode": "trace", "arm": "RA", "members": ["wait", "ans"], "sign": 1,
        "tau": float(consts["tau"]), "label": V4_LABEL,
        "decision": "SIDDHANT_WORK/experiments/V4-FINAL/decision.json", "decision_rule": "prereg-v4 amendment A1",
        "constants_sha256": sha(V4_CONSTANTS), "k_eval": 4, "cap_eval": 4096,
        "small_models": list(fv3.SMALL_MODELS), "normalizers": {"trace": consts["normalizers"]["trace"]},
        "budget": dict(bg.DEFAULTS), "min_call_s": 30.0, "modules_sha256": mods, "fallback_constant": True,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["small-v3", "small-v3-1", "small-v4"], default="small-v3")
    args = ap.parse_args()
    bundle, cfg = {"small-v3": build_v3, "small-v3-1": build_v3_1, "small-v4": build_v4}[args.variant]()
    (bundle / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"{cfg['name']} bundle: arm {cfg['arm']}, tau {cfg['tau']}; modules "
          + ", ".join(f"{k} {v[:12]}" for k, v in cfg["modules_sha256"].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
