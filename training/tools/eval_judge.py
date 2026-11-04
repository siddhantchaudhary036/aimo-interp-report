#!/usr/bin/env python3
"""Score the LLM-judge narrow features (REC-S-064, preregistration-judge.md). **Agent: Siddhant's agent**. CPU, $0.

Inputs: data/modal/<run>/answers.json (from modal_judge.py), data/judge-v1/items.jsonl.gz, labels from
train-main-v2 (rows_small.jsonl) and Meghna's development split (development-only: indicators are compared,
nothing is fit). Baselines on the same cases: RA as shipped in small-v4 (V4-FINAL constants), E1 forced-answer
agreement and the finished share at 4,096 tokens.

  .venv\\Scripts\\python.exe SIDDHANT_WORK/tools/eval_judge.py --run-id RUN-S-071
Writes experiments/<run>/{results.json,case_scores.csv}.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path(__file__).resolve().parents[1]
ROOT = WORK.parent
for sub in ("judge", "v2"):
    sys.path.insert(0, str(WORK / sub))
import features_v2 as fv  # noqa: E402
import judge_v1 as jv  # noqa: E402

DEV = ROOT / "MEGHNA_WORK" / "experiments" / "03-label-lab" / "development_split.csv"
V4 = WORK / "experiments" / "V4-FINAL" / "constants.json"
N_PERM, SEED = 10_000, 1
ARMS = ("J10", "Jx", "Jp")


def auroc(y, x) -> float | None:
    y, x = np.asarray(y, int), np.asarray(x, float)
    pos, neg = x[y == 1], x[y == 0]
    if not len(pos) or not len(neg):
        return None
    return float(((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])).mean())


def _wpa_groups(df: pd.DataFrame, col: str) -> list[tuple[np.ndarray, np.ndarray]]:
    d = df[df[col].notna()]
    return [(g[col].to_numpy(float), g["y"].to_numpy(int)) for _, g in d.groupby("problem_id") if g["y"].nunique() == 2]


def _wpa(groups) -> float:
    vals = []
    for s, y in groups:
        r, n = s[y == 1], s[y == 0]
        vals.append(((r[:, None] > n[None, :]) + 0.5 * (r[:, None] == n[None, :])).mean())
    return float(np.mean(vals))


def wpa_perm(df: pd.DataFrame, col: str) -> dict:
    """Within-problem paired accuracy and its within-problem label-permutation p (one-sided)."""
    groups = _wpa_groups(df, col)
    if not groups:
        return {"wpa": None, "p": None, "n_problems": 0}
    obs = _wpa(groups)
    rng = np.random.default_rng(SEED)
    hits = 0
    for _ in range(N_PERM):
        hits += _wpa([(s, rng.permutation(y)) for s, y in groups]) >= obs - 1e-12
    return {"wpa": round(obs, 4), "p": round((hits + 1) / (N_PERM + 1), 4), "n_problems": len(groups)}


def holm(ps: dict) -> dict:
    items = sorted((p, k) for k, p in ps.items() if p is not None)
    out, run = {}, 0.0
    for i, (p, k) in enumerate(items):
        run = max(run, min(1.0, (len(items) - i) * p))
        out[k] = round(run, 4)
    return out


def judge_name(run_id: str) -> str:
    p = WORK / "data" / "modal" / run_id / "info.json"
    return json.loads(p.read_text(encoding="utf-8")).get("judge", "unknown") if p.exists() else "unknown"


def load_answers(run_id: str) -> dict:
    p = WORK / "data" / "modal" / run_id / "answers.json"
    return json.loads(p.read_text(encoding="utf-8"))


def case_table(answers: dict) -> pd.DataFrame:
    with gzip.open(WORK / "data" / "judge-v1" / "items.jsonl.gz", "rt", encoding="utf-8") as fh:
        items = [json.loads(l) for l in fh if l.strip()]
    rows, qs_all = [], []
    for it in items:
        a = {}
        for qid, _, _ in jv.CROSS:
            v = answers.get(f"{it['key']}|{qid}|")
            a[qid] = None if v is None else v["p_yes"]
        for qid, _, _ in jv.PER_SAMPLE:
            a[qid] = [(answers.get(f"{it['key']}|{qid}|{k}") or {}).get("p_yes") for k in range(len(it["traces"]))]
        qs = jv.case_question_scores(a)
        qs_all.append(qs)
        rows.append({"key": it["key"], "src": it["src"], "model_id": it["model_id"], "case_id": it["case_id"], **qs})
    df = pd.DataFrame(rows)
    dropped = jv.degenerate(qs_all)
    for arm in ARMS:
        df[arm] = [jv.arm_score(q, arm, dropped) for q in qs_all]
    df.attrs["dropped"] = dropped
    return df


def e1_dev() -> pd.DataFrame:
    rows = []
    for m in ("Qwen/Qwen3.5-4B", "Skywork/Skywork-OR1-Math-7B", "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"):
        by: dict = {}
        for f in sorted((WORK / "features" / "cc_v1" / "dev" / m.replace("/", "__")).rglob("chunk_*.jsonl.gz")):
            with gzip.open(f, "rt", encoding="utf-8") as fh:
                for s in [json.loads(x) for x in fh if x.strip()][1:]:
                    if int(s["k"]) < 4:
                        by.setdefault(s["cc_id"], []).append(s)
        for cid, ss in by.items():
            f = fv.case_features([s["prims4096"] for s in sorted(ss, key=lambda s: s["k"])])
            rows.append({"src": "dev", "model_id": m, "case_id": cid, "agree": f["agree"], "wait": f["wait"],
                         "ansminp": f["ansminp"], "tailconf": f["tailconf"],
                         "finished": f["n_finished_within_cap"] / len(ss)})
    return pd.DataFrame(rows)


def e1_train() -> pd.DataFrame:
    d = pd.read_csv(WORK / "features" / "train_e1.csv")
    return pd.DataFrame({"src": "train", "model_id": d["model_id"], "case_id": d["row_idx"].astype(str),
                         "agree": d["agree"], "wait": d["wait"], "ansminp": d["ansminp"], "tailconf": d["tailconf"],
                         "finished": d["n_finished_within_cap"] / 4.0})


def add_ra(df: pd.DataFrame) -> pd.DataFrame:
    c = json.loads(V4.read_text(encoding="utf-8"))
    nm, tau = c["normalizers"]["trace"], float(c["tau"])
    ra = []
    for r in df.itertuples(index=False):
        f = {"agree": r.agree, "wait": r.wait, "ansminp": r.ansminp, "tailconf": r.tailconf}
        ra.append(fv.arm_score("RA", f, fv.z_feats(f, nm[r.model_id])) if r.model_id in nm else np.nan)
    df["RA"] = ra
    df["RA_call"] = df["RA"] >= tau
    return df


def labels() -> pd.DataFrame:
    tr = [json.loads(l) for l in (WORK / "data" / "train-main-v2" / "rows_small.jsonl").read_text(encoding="utf-8")
          .splitlines() if l.strip()]
    t = pd.DataFrame({"src": "train", "case_id": [str(i) for i in range(len(tr))],
                      "model_id": [r["model_id"] for r in tr],
                      "problem_id": [r["family_id"] for r in tr],
                      "y": [{"True": 1, "False": 0}.get(str(r["is_robust"])) for r in tr]})
    d = pd.read_csv(DEV)
    d = d[(~d["base_zero"]) & d["label"].isin(["robust", "spurious"])]
    dv = pd.DataFrame({"src": "dev", "case_id": d["problem_id"], "model_id": d["model_id"],
                       "problem_id": d["problem_id"], "y": (d["label"] == "robust").astype(int)})
    return pd.concat([t, dv], ignore_index=True)


def offset_gate(df: pd.DataFrame, col: str) -> dict:
    d = df[df[col].notna()]
    means = d.groupby("model_id")[col].mean()
    sd_w = float(np.sqrt(d.groupby("model_id")[col].var(ddof=0).mean()))
    pooled = float(d[col].mean())
    dev = {m: round((v - pooled) / sd_w, 3) if sd_w > 0 else None for m, v in means.items()}
    return {"pooled_mean": round(pooled, 4), "within_sd": round(sd_w, 4),
            "model_offset_in_sd": dev, "passed": all(v is not None and abs(v) <= 0.3 for v in dev.values())}


def band_report(lab: pd.DataFrame, col: str) -> dict:
    calls = lab[col].map(jv.band_call)
    decided = calls.notna()
    rule = np.where(decided, calls.fillna(False).astype(bool), lab["RA_call"].astype(bool))
    y = lab["y"].astype(int).to_numpy()
    out = {"n": int(len(lab)), "decided_share": round(float(decided.mean()), 3),
           "decided_acc": round(float((calls[decided].astype(bool).to_numpy() == y[decided.to_numpy()]).mean()), 3)
           if decided.any() else None,
           "decided_true": int((calls == True).sum()), "decided_false": int((calls == False).sum()),  # noqa: E712
           "rule_acc_band_then_RA": round(float((rule == y).mean()), 3),
           "RA_acc": round(float((lab["RA_call"].astype(bool).to_numpy() == y).mean()), 3),
           "always_true_acc": round(float(y.mean()), 3)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    a = ap.parse_args()
    answers = load_answers(a.run_id)
    cases = case_table(answers)
    e1 = add_ra(pd.concat([e1_train(), e1_dev()], ignore_index=True))
    df = cases.merge(e1, on=["src", "model_id", "case_id"], how="left")
    lab_all = df.merge(labels(), on=["src", "model_id", "case_id"], how="inner")
    lab_all = lab_all[lab_all["y"].notna()].copy()
    lab_all["y"] = lab_all["y"].astype(int)
    dev, tr = lab_all[lab_all["src"] == "dev"], lab_all[lab_all["src"] == "train"]

    cols = list(ARMS) + ["RA", "agree", "finished"] + list(jv.QIDS)
    dev_wpa = {c: wpa_perm(dev, c) for c in cols}
    holm_p = holm({c: dev_wpa[c]["p"] for c in ARMS})
    res = {
        "run_id": a.run_id, "recipe": "REC-S-064", "created": datetime.now().isoformat(timespec="seconds"),
        "judge": f"{judge_name(a.run_id)}, P(yes) from next-token logprobs",
        "n_answers": len(answers), "dropped_degenerate": cases.attrs["dropped"],
        "label_positive_rate": round(float(lab_all["y"].mean()), 4),
        "dev": {"n_labelled": int(len(dev)), "wpa": dev_wpa, "holm_p": holm_p,
                "auroc": {c: (None if (v := auroc(dev.dropna(subset=[c])["y"], dev.dropna(subset=[c])[c])) is None
                              else round(v, 4)) for c in cols}},
        "train": {"n_labelled": int(len(tr)),
                  "auroc": {c: (None if (v := auroc(tr.dropna(subset=[c])["y"], tr.dropna(subset=[c])[c])) is None
                                else round(v, 4)) for c in cols},
                  "note": "between-problem only (0 within-problem pairs); RA is in-sample (refit on train)"},
        "band": {arm: {"dev": band_report(dev, arm), "train": band_report(tr, arm)} for arm in ARMS},
        "offset_gate": {arm: offset_gate(df, arm) for arm in ARMS},
        "score_by_model": {arm: df.groupby("model_id")[arm].describe()[["mean", "std", "min", "max"]].round(3)
                           .to_dict("index") for arm in ARMS},
    }
    decision = {}
    for arm in ARMS:
        w = dev_wpa[arm]
        crit = {"a_wpa_ge_0.60_holm_lt_0.10": bool(w["wpa"] is not None and w["wpa"] >= 0.60 and holm_p.get(arm, 1) < 0.10),
                "b_ge_RA_and_agree": bool(w["wpa"] is not None and w["wpa"] >= (dev_wpa["RA"]["wpa"] or 0)
                                          and w["wpa"] >= (dev_wpa["agree"]["wpa"] or 0)),
                "c_offset_gate": res["offset_gate"][arm]["passed"],
                "d_train_auroc_gt_0.5": bool((res["train"]["auroc"][arm] or 0) > 0.5)}
        decision[arm] = {"criteria": crit, "passed": all(crit.values())}
    winner = next((arm for arm in ARMS if decision[arm]["passed"]), None)
    res["decision"] = {"per_arm": decision, "lead_arm": winner,
                       "verdict": "PASS: candidate member, needs fresh non-leaked confirmation" if winner else "FAIL"}
    out = WORK / "experiments" / a.run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    df.to_csv(out / "case_scores.csv", index=False, lineterminator="\n")
    print(json.dumps({"dropped": res["dropped_degenerate"], "dev_wpa": {c: dev_wpa[c] for c in cols},
                      "holm": holm_p, "dev_auroc": res["dev"]["auroc"], "train_auroc": res["train"]["auroc"],
                      "band": res["band"], "offset": res["offset_gate"], "decision": res["decision"]}, indent=1,
                     default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
