#!/usr/bin/env python3
"""CPU replay and report for a small-v2 GPU preflight (plan item 13). **Agent: Siddhant's agent**.

Reads `<run-dir>/preflight.json` (written by modal_preflight.py) and checks:
  1. validity: predictions for all 37 cases, real bools, 0 invalid;
  2. score parity (exact): our recount of accuracy on the 34 labeled cases = upstream scoring.py;
  3. decision replay (exact): re-applying features_v2.z_feats / arm_score / predict with the bundle's
     config.json to every logged per-case feature row reproduces the logged and the ingestion
     prediction (a deadline-truncated case must be True);
  4. timing: per call call_s, call_s per case, gen_s, tok/s, cap-hit rate, truncated cases, VRAM;
     projected per-case time and the 102 s (0.6 x 170 s) criterion;
  5. GPU alone / shuffled vs ingestion: prediction agreement and feature differences per case, and
     whether every invariance mismatch is explained by a logged fallback or a feature difference;
  6. parity with the offline train-at-E1 features (`features/train_e1.csv`, vLLM): agreement of the
     bundle predictions with the RA predictions computed from the train features, per-model feature
     means, and accuracy of both on the 34 labeled cases (flag if agreement < 0.70).
Writes `<run-dir>/replay.json` and prints `replay mismatches=<n>`.

  .venv\\Scripts\\python.exe SIDDHANT_WORK/tools/preflight_replay_v2.py --run-dir SIDDHANT_WORK/data/modal/RUN-S-046
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "v2"))
import features_v2 as fv  # noqa: E402

CASES = WORK / "data" / "train-main-v2" / "cases_small" / "input" / "cases.jsonl"
LABELS = WORK / "data" / "train-main-v2" / "cases_small" / "reference" / "labels.jsonl"
CONFIG = WORK / "bundles" / "small-v2" / "config.json"
TRAIN_E1 = WORK / "features" / "train_e1.csv"
PER_CASE_LIMIT_S = 170.0 * 0.6


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def case_key(problem: str) -> str:
    return hashlib.sha256(str(problem).encode("utf-8")).hexdigest()[:12]


def _num(x):
    return float(x) if isinstance(x, (int, float)) else float("nan")


def replay_case(ev: dict, cfg: dict) -> bool:
    """Recompute one prediction from a logged `case` event and the shipped constants."""
    if ev.get("fallback") is not None and ev.get("score") is None:
        return True
    feats = {"agree": ev.get("agree"), "wait": _num(ev.get("wait")), "ansminp": _num(ev.get("ansminp")),
             "tailconf": _num(ev.get("tailconf"))}
    z = fv.z_feats(feats, cfg["normalizers"][ev["model_id"]])
    return fv.predict(fv.arm_score(cfg["arm"], feats, z), float(cfg["tau"]))


def ra_from_train(row: dict, cfg: dict) -> bool:
    feats = {f: _num(row.get(f)) for f in ("agree", "wait", "ansminp", "tailconf")}
    z = fv.z_feats(feats, cfg["normalizers"][row["model_id"]])
    return fv.predict(fv.arm_score(cfg["arm"], feats, z), float(cfg["tau"]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    a = ap.parse_args()
    run_dir = a.run_dir if a.run_dir.is_absolute() else Path.cwd() / a.run_dir
    rep = json.loads((run_dir / "preflight.json").read_text(encoding="utf-8"))
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    cases = _jsonl(CASES)
    labels = {r["id"]: r["is_robust"] for r in _jsonl(LABELS)}
    preds = rep.get("predictions", {})
    key_to_ids: dict[tuple, list[str]] = {}
    for c in cases:
        key_to_ids.setdefault((c["model_id"], case_key(c["problem"])), []).append(c["id"])
    out: dict = {"run_id": rep.get("run_id"), "zip_sha256": rep.get("zip_sha256"),
                 "zip_sha_matches": rep.get("zip_sha_matches"), "small_txt_at_root": rep.get("small_txt_at_root")}
    problems: list[str] = []

    # 1. validity
    n_valid = rep.get("n_valid")
    out["validity"] = {"n_cases": rep.get("n_cases"), "n_predictions": rep.get("n_predictions"), "n_valid": n_valid,
                       "coverage": (n_valid / rep["n_cases"]) if rep.get("n_cases") else None,
                       "invalid": (rep.get("n_cases") or 0) - (n_valid or 0)}
    if out["validity"]["invalid"] or rep.get("n_predictions") != rep.get("n_cases"):
        problems.append("invalid or missing predictions")

    # 2. score parity
    lab_ids = [i for i in labels if i in preds]
    recount = sum(preds[i] is labels[i] for i in lab_ids) / len(lab_ids) if lab_ids else None
    sc = rep.get("scores_labeled34") or {}
    acc = sc.get("accuracy")
    out["score_parity"] = {"n_labeled": len(lab_ids), "recount_accuracy": recount, "scoring_py": sc,
                           "exact": acc is not None and recount is not None and abs(acc - recount) < 1e-12}
    if not out["score_parity"]["exact"]:
        problems.append("score parity failed")

    # 3. decision replay
    ing_cases = [e for e in rep.get("aimo_log", []) if e.get("event") == "case"]
    mism, logged = [], {}
    for ev in ing_cases:
        ids = key_to_ids.get((ev["model_id"], ev["case"]), [])
        got = replay_case(ev, cfg)
        for cid in ids:
            logged[cid] = ev
            if got is not bool(ev["pred"]) or preds.get(cid) is not got:
                mism.append({"id": cid, "replay": got, "logged": ev["pred"], "ingestion": preds.get(cid)})
        if not ids:
            mism.append({"case": ev["case"], "model_id": ev["model_id"], "error": "no matching case id"})
    out["decision_replay"] = {"n_case_events": len(ing_cases), "n_ids_covered": len(logged),
                              "mismatches": mism,
                              "fallbacks": {cid: e["fallback"] for cid, e in logged.items() if e.get("fallback")}}
    if mism or len(logged) != len(cases):
        problems.append(f"decision replay: {len(mism)} mismatches, {len(logged)}/{len(cases)} ids covered")

    # 4. timing
    calls = [e for e in rep.get("aimo_log", []) if e.get("event") == "call_end"]
    errors = [e for e in rep.get("aimo_log", []) if e.get("event") == "call_error"]
    keys = ("model_id", "n", "fallback_path", "load_s", "gen_s", "forced_s", "new_tokens", "tok_s", "tok_s_per_seq",
            "batch_size", "n_batches", "n_seqs", "cap_hit_rate", "n_forced", "n_forced_missing",
            "n_truncated_cases", "deadline_tripped", "peak_vram_gib", "call_s", "call_s_per_case", "true_share")
    out["calls"] = [{k: e.get(k) for k in keys} for e in calls]
    total_call_s = sum(e.get("call_s") or 0 for e in calls)
    out["timing"] = {"ingestion_wall_s": rep.get("ingestion_wall_s"), "sum_call_s": round(total_call_s, 1),
                     "per_case_s": round(total_call_s / len(cases), 1) if cases else None,
                     "max_call_s_per_case": max((e.get("call_s_per_case") or 0) for e in calls) if calls else None,
                     "any_deadline_tripped": any(e.get("deadline_tripped") for e in calls),
                     "max_peak_vram_gib": max((e.get("peak_vram_gib") or 0) for e in calls) if calls else None,
                     "call_errors": errors}
    if errors:
        problems.append(f"{len(errors)} call_error events")
    if out["timing"]["max_call_s_per_case"] and out["timing"]["max_call_s_per_case"] > PER_CASE_LIMIT_S:
        problems.append("a call exceeded 102 s per case")
    if out["timing"]["any_deadline_tripped"]:
        problems.append("deadline tripped during ingestion")

    # 5. GPU alone / shuffled vs ingestion
    inv = rep.get("invariance", {})
    inv_cases = [e for e in rep.get("invariance_aimo_log", []) if e.get("event") == "case"]
    by_id_inv: dict[str, list[dict]] = {}
    for ev in inv_cases:
        for cid in key_to_ids.get((ev["model_id"], ev["case"]), []):
            by_id_inv.setdefault(cid, []).append(ev)
    comp = []
    for cid, evs in by_id_inv.items():
        base = logged.get(cid)
        for ev in evs:
            d = {"id": cid, "model_id": ev["model_id"], "pred_ingestion": base and base["pred"], "pred_rerun": ev["pred"],
                 "fallback_rerun": ev.get("fallback"), "same_pred": bool(base) and base["pred"] == ev["pred"]}
            for f in ("agree", "wait", "ansminp", "score"):
                x, y = (base or {}).get(f), ev.get(f)
                d[f"d_{f}"] = (abs(_num(x) - _num(y)) if isinstance(x, (int, float)) and isinstance(y, (int, float)) else None)
            d["same_features"] = all((d[f"d_{f}"] or 0) < 1e-9 for f in ("agree", "wait", "ansminp")) \
                and ev.get("modal") == (base or {}).get("modal")
            comp.append(d)
    unexplained = [c for c in comp if not c["same_pred"] and c["same_features"] and not c["fallback_rerun"]]
    out["gpu_invariance"] = {"passed_strict": inv.get("passed"), "mismatches": inv.get("mismatches"),
                             "models": inv.get("models"), "n_reruns": len(comp),
                             "pred_agreement": round(sum(c["same_pred"] for c in comp) / len(comp), 3) if comp else None,
                             "feature_identical_share": round(sum(c["same_features"] for c in comp) / len(comp), 3) if comp else None,
                             "per_case": comp, "unexplained_mismatches": unexplained}
    if unexplained:
        problems.append(f"{len(unexplained)} invariance mismatches not explained by features or fallback")

    # 6. parity with train-at-E1 features (vLLM traces, first 4 of 8 samples at cap 4096)
    import pandas as pd

    tr = pd.read_csv(TRAIN_E1).sort_values("row_idx").reset_index(drop=True)
    par = []
    for idx, c in enumerate(cases):
        row = tr.iloc[idx].to_dict()
        assert row["model_id"] == c["model_id"], "train_e1 row order differs from cases.jsonl"
        ev = logged.get(c["id"], {})
        par.append({"id": c["id"], "model_id": c["model_id"], "bundle": preds.get(c["id"]),
                    "train_e1": ra_from_train(row, cfg), "label": labels.get(c["id"]),
                    "wait_bundle": ev.get("wait"), "wait_train": row["wait"],
                    "ansminp_bundle": ev.get("ansminp"), "ansminp_train": row["ansminp"],
                    "agree_bundle": ev.get("agree"), "agree_train": row["agree"]})
    agree = sum(p["bundle"] is p["train_e1"] for p in par) / len(par)
    lab = [p for p in par if p["label"] is not None]
    per_model = {}
    for m in sorted({p["model_id"] for p in par}):
        ps = [p for p in par if p["model_id"] == m]
        mean = lambda k: (sum(_num(p[k]) for p in ps if math.isfinite(_num(p[k]))) /  # noqa: E731
                          max(1, sum(1 for p in ps if math.isfinite(_num(p[k])))))
        per_model[m] = {"n": len(ps), "pred_agreement": round(sum(p["bundle"] is p["train_e1"] for p in ps) / len(ps), 3),
                        "true_share_bundle": round(sum(bool(p["bundle"]) for p in ps) / len(ps), 3),
                        "true_share_train": round(sum(p["train_e1"] for p in ps) / len(ps), 3),
                        **{f"mean_{k}": round(mean(k), 4) for k in ("wait_bundle", "wait_train", "ansminp_bundle",
                                                                     "ansminp_train", "agree_bundle", "agree_train")}}
    out["train_parity"] = {"pred_agreement": round(agree, 3), "flag_below_0.70": agree < 0.70,
                           "acc34_bundle": round(sum(p["bundle"] is p["label"] for p in lab) / len(lab), 3),
                           "acc34_train_e1": round(sum(p["train_e1"] is p["label"] for p in lab) / len(lab), 3),
                           "per_model": per_model, "rows": par}

    out["problems"] = problems
    n_mism = len(mism) + len(unexplained)
    (run_dir / "replay.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(f"validity: {out['validity']}")
    print(f"score parity: recount {recount} vs scoring.py {acc} exact={out['score_parity']['exact']}")
    print(f"timing: {out['timing']['sum_call_s']} s over {len(cases)} cases = {out['timing']['per_case_s']} s/case; "
          f"max call s/case {out['timing']['max_call_s_per_case']}; deadline tripped "
          f"{out['timing']['any_deadline_tripped']}; peak VRAM {out['timing']['max_peak_vram_gib']} GiB")
    for c in out["calls"]:
        print("  call " + " ".join(f"{k}={v}" for k, v in c.items()))
    g = out["gpu_invariance"]
    print(f"gpu invariance: strict passed={g['passed_strict']} reruns={g['n_reruns']} pred agreement="
          f"{g['pred_agreement']} identical features={g['feature_identical_share']} unexplained={len(unexplained)}")
    t = out["train_parity"]
    print(f"train-E1 parity: pred agreement {t['pred_agreement']} (flag<0.70 {t['flag_below_0.70']}); acc34 bundle "
          f"{t['acc34_bundle']} vs train-E1 {t['acc34_train_e1']}")
    for m, v in t["per_model"].items():
        print(f"  {m}: " + " ".join(f"{k}={x}" for k, x in v.items()))
    print(f"problems: {problems or 'none'}")
    print(f"replay mismatches={n_mism}")
    return 0 if n_mism == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
