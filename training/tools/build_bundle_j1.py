#!/usr/bin/env python3
"""Assemble the small-j1 bundle (REC-S-065). **Agent: Siddhant's agent**. CPU, $0, no metrics.

- small-v4's modules byte-identical (runtime, features, sampler, budget), plus
- aimo_j_sampler.py = v3/sampler_v3.py with one added line that keeps each case's K generated id lists
  (the judge input); asserted to be the only change,
- aimo_judge_v1.py = judge/judge_v1.py and aimo_judge_hf.py = judge/judge_hf.py, byte-identical,
- config.json from experiments/J1-FINAL (arm V, tau) and V4-FINAL (RA fallback).
`bundles/small-j1/solution.py` is written by hand and is not touched here.

  .venv\\Scripts\\python.exe SIDDHANT_WORK/tools/build_bundle_j1.py
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "tools"))
import build_bundle_v3 as b3  # noqa: E402

BUNDLE = WORK / "bundles" / "small-j1"
J1 = WORK / "experiments" / "J1-FINAL"
ANCHOR = '            cases[i]["features"] = feats\n'
ADDED = ('            cases[i]["gens"] = [list(rows[j]["gen"][:cap]) for _k, j in sorted(by_case[i])]'
         '  # small-j1: judge input\n')
JUDGE = {"per_case_prior_s": 6.0, "reserve_base_s": 20.0, "reserve_per_case_s": 6.0, "reserve_max_frac": 0.5,
         "min_judge_s": 30.0}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    consts = json.loads((J1 / "constants.json").read_text(encoding="utf-8"))
    dec = json.loads((J1 / "decision.json").read_text(encoding="utf-8"))
    if dec["constants_sha256"] != sha(J1 / "constants.json") or dec["ship"] != "small-j1" or consts["arm"] != "V":
        raise SystemExit("J1-FINAL decision does not match constants / arm V")
    v4 = json.loads(b3.V4_CONSTANTS.read_text(encoding="utf-8"))
    mods = b3.copy_modules(BUNDLE)
    src = (WORK / "v3" / "sampler_v3.py").read_text(encoding="utf-8")
    if src.count(ANCHOR) != 1:
        raise SystemExit("sampler anchor not found exactly once")
    sj = src.replace(ANCHOR, ANCHOR + ADDED)
    (BUNDLE / "aimo_j_sampler.py").write_text(sj, encoding="utf-8", newline="\n")
    shutil.copyfile(WORK / "judge" / "judge_v1.py", BUNDLE / "aimo_judge_v1.py")
    shutil.copyfile(WORK / "judge" / "judge_hf.py", BUNDLE / "aimo_judge_hf.py")
    for name in ("aimo_j_sampler.py", "aimo_judge_v1.py", "aimo_judge_hf.py"):
        mods[name] = sha(BUNDLE / name)
    cfg = {
        "name": "small-j1", "track": "small", "mode": "judge", "arm": "V", "questions": consts["questions"],
        "tau": float(consts["tau"]), "judge_model": consts["judge"], "judge_date": consts["judge_date"],
        "label": ("EXPERIMENT (Siddhant's call): gpt-oss-120b verification judge, V = mean(S1, S2); questions chosen "
                  "on the leaked dev split (comparison only), tau fit on train-main-v2 (RUN-S-073); not gate-passed"),
        "decision": "SIDDHANT_WORK/experiments/J1-FINAL/decision.json",
        "prereg": consts["prereg"], "prereg_sha256": consts["prereg_sha256"],
        "constants_sha256": sha(J1 / "constants.json"), "k_eval": 4, "cap_eval": 4096,
        "judge": dict(JUDGE),
        "ra_fallback": {"tau": float(v4["tau"]), "normalizers": v4["normalizers"]["trace"],
                        "constants_sha256": sha(b3.V4_CONSTANTS)},
        "budget": dict(b3.bg.DEFAULTS), "min_call_s": 30.0, "modules_sha256": mods, "fallback_constant": True,
    }
    (BUNDLE / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"small-j1 bundle: arm V, tau {cfg['tau']}; modules "
          + ", ".join(f"{k} {v[:12]}" for k, v in mods.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
