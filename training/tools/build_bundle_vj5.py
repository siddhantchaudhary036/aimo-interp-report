#!/usr/bin/env python3
"""Assemble the small-vj5 bundle: equal-weight RA + gpt-oss judge V + sample agreement (arm Z3, REC-S-067).

**Agent: Siddhant's agent.** CPU, $0. Siddhant's call (2026-10-15): ship the Z3 combination without further tests.
- Constants: Z3 from RUN-S-077 (z mean/SD over the 37 train rows, τ by LOFO on the 34 labelled train rows),
  written to experiments/VJ5-FINAL/constants.json; RA member = small-v3-1's rule (prereg-sub2 normalizers).
- Modules: small-j1's, byte-identical (small-v4 modules + aimo_j_sampler + aimo_judge_v1/hf).
`bundles/small-vj5/solution.py` is written by hand and is not touched here.

  .venv\\Scripts\\python.exe SIDDHANT_WORK/tools/build_bundle_vj5.py
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "tools"))
import build_bundle_j1 as bj  # noqa: E402

J1 = WORK / "bundles" / "small-j1"
BUNDLE = WORK / "bundles" / "small-vj5"
RUN = WORK / "experiments" / "RUN-S-077" / "results.json"
SUB2 = WORK / "experiments" / "PREREG-SUB2" / "constants.json"
FINAL = WORK / "experiments" / "VJ5-FINAL"
COPY = ("aimo_v1_runtime.py", "aimo_v2_features.py", "aimo_v2_sampler.py", "aimo_v3_budget.py", "aimo_v3_features.py",
        "aimo_v3_sampler.py", "aimo_j_sampler.py", "aimo_judge_v1.py", "aimo_judge_hf.py")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    res = json.loads(RUN.read_text(encoding="utf-8"))
    z3 = res["arms"]["Z3"]
    sub2 = json.loads(SUB2.read_text(encoding="utf-8"))
    j1cfg = json.loads((J1 / "config.json").read_text(encoding="utf-8"))
    FINAL.mkdir(parents=True, exist_ok=True)
    consts = {"schema": "small-vj5 constants v1", "created": datetime.now().isoformat(timespec="seconds"),
              "arm": "Z3", "inputs": ["RA", "V", "agree"], "z_mu": res["z_mu"], "z_sd": res["z_sd"],
              "tau": float(z3["tau"]), "tau_ra": float(sub2["tau"]["RA"]), "tau_v": float(j1cfg["tau"]),
              "evidence": "RUN-S-077 (train LOFO AUROC 0.721, dev WPA 0.650 comparison-only; not gate-passed)",
              "prereg": "preregistration-ens2.md"}
    (FINAL / "constants.json").write_text(json.dumps(consts, indent=2) + "\n", encoding="utf-8", newline="\n")
    BUNDLE.mkdir(parents=True, exist_ok=True)
    mods = {}
    for name in COPY:
        shutil.copyfile(J1 / name, BUNDLE / name)
        mods[name] = sha(BUNDLE / name)
        if mods[name] != j1cfg["modules_sha256"][name]:
            raise SystemExit(f"{name} differs from small-j1's recorded hash")
    cfg = {
        "name": "small-vj5", "track": "small", "mode": "ensemble", "arm": "Z3", "inputs": consts["inputs"],
        "label": ("EXPERIMENT (Siddhant's call): equal-weight z-mean of RA (small-v3-1), gpt-oss judge V (small-j1) "
                  "and sample agreement; tau by LOFO on train; RUN-S-077; not gate-passed"),
        "z_mu": consts["z_mu"], "z_sd": consts["z_sd"], "tau": consts["tau"],
        "ra": {"tau": consts["tau_ra"], "normalizers": sub2["normalizers"]["trace"], "source": "PREREG-SUB2"},
        "constants_sha256": sha(FINAL / "constants.json"),
        "judge_model": j1cfg["judge_model"], "judge_date": j1cfg["judge_date"], "judge": j1cfg["judge"],
        "k_eval": j1cfg["k_eval"], "cap_eval": j1cfg["cap_eval"], "budget": j1cfg["budget"],
        "min_call_s": j1cfg["min_call_s"], "modules_sha256": mods, "fallback_constant": True,
    }
    (BUNDLE / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"small-vj5: Z3 tau {cfg['tau']}, z_mu {cfg['z_mu']}, z_sd {cfg['z_sd']}; {len(mods)} modules copied")
    _ = bj  # same module set as small-j1 (asserted by hash)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
