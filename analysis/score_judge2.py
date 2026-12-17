"""Score G1 (RUN-S-079) under PREREG-G1.md. **Agent: Siddhant's agent** (2026-11-03). CPU only.

Writes writeup/out/judge2_case_scores.csv (per case, both judges), judge2_sample_scores.csv (per sample, with gold)
and judge2_results.json (positive control, frozen small-j1 rule on the clean lab, the H3 family).
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
if paths.RELEASE:  # needs inputs we do not release; its outputs are in outputs/
    paths.need(None, "clean-lab traces and raw judge prompts from gpu/modal_judge2.py")
HERE = Path(__file__).resolve().parent
WU = HERE.parent
WORK = WU.parent
sys.path[:0] = [str(paths.JUDGE), str(HERE)]
import judge_v1 as jv  # noqa: E402
import reader_table as rtab  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
OUT = paths.OUT
RUN = paths.need(WORK / "data" / "modal" / "RUN-S-079" / "RUN-S-079" if paths.WORK else None, "raw judge answers and clean-lab traces from gpu/modal_judge2.py")
JUDGES = {"qwen": "Qwen__Qwen3.5-4B", "oss": "openai__gpt-oss-120b"}
TAU_V, TAU_RA = 0.119826407399, 0.388566004546
SEED = 1234


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    items = [json.loads(l) for l in gzip.open(WU / "gpu" / "data" / "items_v2.jsonl.gz", "rt", encoding="utf-8")]
    golds = json.loads((WU / "gpu" / "data" / "golds_v2.json").read_text(encoding="utf-8"))
    ans = {j: json.loads((RUN / d / "answers.json").read_text(encoding="utf-8")) for j, d in JUDGES.items()}
    cases, samples = [], []
    for it in items:
        K = len(it["traces"])
        row = {"src": it["src"], "model_id": it["model_id"], "case_id": str(it["case_id"])}
        for j, a in ans.items():
            g = lambda q, k="": (a.get(f"{it['key']}|{q}|{k}") or {}).get("p_yes")  # noqa: E731
            for q in ("Q1", "Q2"):
                v = [g(q, k) for k in range(K)]
                row[f"{j}_{q}"] = float(np.nanmean([x for x in v if x is not None])) if any(x is not None for x in v) else np.nan
            row[f"{j}_Q3"] = g("Q3")
            if it["qset"] == "full":
                av = {q: g(q) for q, _, _ in jv.CROSS}
                av.update({q: [g(q, k) for k in range(K)] for q, _, _ in jv.PER_SAMPLE})
                qs = jv.case_question_scores(av)
                for arm in jv.ARMS:
                    row[f"{j}_{arm}"] = jv.arm_score(qs, arm, ())
                row[f"{j}_S1"], row[f"{j}_S2"] = qs["S1"], qs["S2"]
                row[f"{j}_V"] = (qs["S1"] + qs["S2"]) / 2.0
        for k in range(K):
            samples.append({"src": it["src"], "model_id": it["model_id"], "case_id": str(it["case_id"]), "k": k,
                            "gold": (golds.get(it["key"]) or [None] * K)[k]})
        cases.append(row)
    S = pd.DataFrame(samples)
    for j, a in ans.items():
        S[f"{j}_Q1"] = [(a.get(f"{s.src}|{s.model_id}|{s.case_id}|Q1|{s.k}") or {}).get("p_yes") for s in S.itertuples()]
        S[f"{j}_Q2"] = [(a.get(f"{s.src}|{s.model_id}|{s.case_id}|Q2|{s.k}") or {}).get("p_yes") for s in S.itertuples()]
    return pd.DataFrame(cases), S


def auroc_boot(y, s, groups, rng, n=2000):
    y, s, groups = np.asarray(y, int), np.asarray(s, float), np.asarray(groups)
    a = rtab.auroc(y, s)
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    bs = []
    for _ in range(n):
        ii = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        bs.append(rtab.auroc(y[ii], s[ii]))
    return {"auroc": round(a, 3), "ci": [round(float(np.nanpercentile(bs, 2.5)), 3),
                                          round(float(np.nanpercentile(bs, 97.5)), 3)], "n": int(len(y)),
            "base_rate": round(float(y.mean()), 3)}


def main() -> int:
    rng = np.random.default_rng(SEED)
    C, S = load()
    C.to_csv(OUT / "judge2_case_scores.csv", index=False, lineterminator="\n")
    S.to_csv(OUT / "judge2_sample_scores.csv", index=False, lineterminator="\n")
    res = {"run": "RUN-S-079"}
    # 1. positive control: per-sample correctness
    pc = {}
    for src in ("lab", "dev"):
        d = S[(S["src"] == src) & S["gold"].notna()]
        for j in JUDGES:
            dd = d[d[f"{j}_Q1"].notna()]
            pc[f"{src}_{j}_Q1"] = auroc_boot(dd["gold"].astype(int), dd[f"{j}_Q1"], dd["case_id"], rng)
            pc[f"{src}_{j}_Q2_vs_correct"] = auroc_boot(dd["gold"].astype(int), dd[f"{j}_Q2"], dd["case_id"], rng)
    res["positive_control_per_sample"] = pc
    # 2. clean lab: frozen small-j1 rule, RA, always-true
    lab = rtab.lab_cases()   # merges judge2_case_scores.csv written above
    L = lab[lab["y"].notna()].copy()
    y = L["y"].astype(int).to_numpy()

    def calls(pred):
        pred = np.asarray(pred, int)
        tpr = float((pred[y == 1] == 1).mean()); tnr = float((pred[y == 0] == 0).mean())
        return {"acc": round(float((pred == y).mean()), 3), "bal_acc": round((tpr + tnr) / 2, 3),
                "pred_robust": int(pred.sum()), "n": int(len(y))}
    res["frozen_rules_lab"] = {"small_j1_V": calls(L["oss_V"] >= TAU_V), "small_v3_1_RA": calls(L["RA"] >= TAU_RA),
                               "always_true": calls(np.ones(len(y))), "label_robust_rate": round(float(y.mean()), 3)}
    # 3. H3 family on the clean lab (z within model, WPA, Holm) via the reader-table machinery
    fam = ["oss_V", "oss_Q2", "qwen_Q2", "oss_Q1"]
    h3, ps = {}, {}
    for col in fam:
        lab[f"z_{col}"] = rtab.zwithin(lab, col)
        m = rtab.metrics(lab, f"z_{col}", rng)
        h3[col] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()}
        ps[col] = m.get("wpa_p")
    for col, hp in rtab.holm(ps).items():
        h3[col]["wpa_p_holm_family"] = round(hp, 3)
    res["H3_lab"] = h3
    # problem-identity share of each judge score (eta^2 by problem) on lab + dev
    eta = {}
    for src in ("lab", "dev"):
        d = C[C["src"] == src]
        for col in [c for c in d.columns if c.startswith(("oss_", "qwen_"))]:
            x = d[[col, "case_id"]].dropna()
            if len(x) > 10:
                tot = float(((x[col] - x[col].mean()) ** 2).sum())
                wi = float(((x[col] - x.groupby("case_id")[col].transform("mean")) ** 2).sum())
                eta[f"{src}_{col}"] = round(1 - wi / tot, 3) if tot > 0 else None
    res["eta2_problem"] = eta
    (OUT / "judge2_results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps(res, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
