"""WP2: one protocol for every trace reader we scored. **Agent: Siddhant's agent** (2026-11-03). CPU only.

For each (dataset, reader):
  - the reader is z-scored within model on all cases of that dataset (label-free; removes per-model offsets),
    then signed by its pre-registered direction (higher = more robust);
  - AUROC on labelled cases, with a 95% problem-bootstrap CI (2,000 draws);
  - AUROC of the problem mean of the signed score (the problem-identity part of the across-problem signal);
  - within-problem pairwise accuracy (WPA; mixed problems; ties 0.5; mean over problems), 95% bootstrap CI over
    mixed problems and a one-sided within-problem label-permutation p (10,000), Holm within reader family.
Datasets: dev (Meghna's leaked development split: comparison only, nothing fitted ships), lab (clean, non-leaked
26 problems), train (train-main-v2 small rows: AUROC only, 0 mixed problems).
Writes writeup/out/reader_table.json, reader_table.csv and cases_<dataset>.csv.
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
    paths.need(None, "raw per-sample feature chunks and the lab's feature tables")
HERE = Path(__file__).resolve().parent
WU = HERE.parent
WORK = WU.parent
REPO = WORK.parent
sys.path[:0] = [str(WU / "robustlabel"), str(paths.TOOLS)]
import labelmech as lm  # noqa: E402
import eval_judge as ej  # noqa: E402
import ens_v3j1 as ev  # noqa: E402  (RA with the shipped small-v3-1 normalisers)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
OUT = paths.OUT
MEG = paths.need(REPO / "MEGHNA_WORK" / "experiments" if paths.REPO else None, "raw feature tables of the label lab")
SEED, NBOOT, NPERM = 1234, 2000, 10000
MODELS3 = ("Qwen/Qwen3.5-4B", "Skywork/Skywork-OR1-Math-7B", "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B")

# reader -> (family, sign); sign +1 means higher raw value = more robust (pre-registered directions)
READERS = {
    "agree": ("E1 trace scalars", +1), "wait": ("E1 trace scalars", -1), "ansminp": ("E1 trace scalars", +1),
    "tailconf": ("E1 trace scalars", +1), "finished": ("E1 trace scalars", +1), "t5": ("E1 trace scalars", -1),
    "RA": ("Shipped reader (small-v3-1)", +1),
    "qwen_J10": ("LLM judge, Qwen3.5-4B", +1), "qwen_Jx": ("LLM judge, Qwen3.5-4B", +1),
    "qwen_Jp": ("LLM judge, Qwen3.5-4B", +1), "qwen_V": ("LLM judge, Qwen3.5-4B", +1),
    "oss_J10": ("LLM judge, gpt-oss-120b", +1), "oss_Jx": ("LLM judge, gpt-oss-120b", +1),
    "oss_Jp": ("LLM judge, gpt-oss-120b", +1), "oss_V": ("Shipped reader (small-j1)", +1),
    "oss_S1": ("LLM judge, gpt-oss-120b", +1), "oss_S2": ("LLM judge, gpt-oss-120b", +1),
    "T1": ("Entropy / commitment (T1-T5)", -1), "T2": ("Entropy / commitment (T1-T5)", -1),
    "T3": ("Entropy / commitment (T1-T5)", -1), "T4": ("Entropy / commitment (T1-T5)", +1),
    "T5": ("Entropy / commitment (T1-T5)", -1),
    "R1": ("Counterfactual prefill", +1), "R2": ("Counterfactual prefill", +1), "R3": ("Counterfactual prefill", +1),
    "kl_distractor": ("Counterfactual prefill", +1), "kl_rephrase": ("Counterfactual prefill", +1),
    "gdrop_distractor": ("Counterfactual prefill", +1), "gdrop_rephrase": ("Counterfactual prefill", +1),
    "acc4k": ("Difficulty reference", +1), "noise_risk": ("Difficulty reference", -1),
    "oss_Q1": ("LLM judge v2 (direct questions)", +1), "oss_Q2": ("LLM judge v2 (direct questions)", +1),
    "oss_Q3": ("Difficulty reference", +1),
    "qwen_Q1": ("LLM judge v2 (direct questions)", +1), "qwen_Q2": ("LLM judge v2 (direct questions)", +1),
    "qwen_Q3": ("Difficulty reference", +1),
    "probe": ("Hidden-state probe (target model)", +1),
}


# ----------------------------------------------------------------------------- data

def judge_scores(run: str, prefix: str) -> pd.DataFrame:
    cs = pd.read_csv(WORK / "experiments" / run / "case_scores.csv")
    cs["V"] = (cs["S1"] + cs["S2"]) / 2.0
    keep = {"J10": "J10", "Jx": "Jx", "Jp": "Jp", "V": "V", "S1": "S1", "S2": "S2"}
    out = cs[["src", "model_id", "case_id"]].copy()
    for k, v in keep.items():
        out[f"{prefix}_{k}"] = cs[v]
    out["case_id"] = out["case_id"].astype(str)
    return out


def acc_from_chunks(phase: str) -> pd.DataFrame:
    rows = []
    for m in MODELS3:
        by: dict = {}
        for f in sorted((WORK / "features" / "cc_v1" / phase / m.replace("/", "__")).rglob("chunk_*.jsonl.gz")):
            with gzip.open(f, "rt", encoding="utf-8") as fh:
                for s in [json.loads(x) for x in fh if x.strip()][1:]:
                    if int(s["k"]) < 4:
                        by.setdefault(s["cc_id"], []).append(bool(s["correct"]))
        rows += [{"model_id": m, "case_id": c, "acc4k": float(np.mean(v)), "n_acc4k": len(v)} for c, v in by.items()]
    return pd.DataFrame(rows)


def dev_cases() -> pd.DataFrame:
    e1 = ej.e1_dev()
    e1["RA"] = ev.ra(e1)
    e1["case_id"] = e1["case_id"].astype(str)
    df = e1.merge(acc_from_chunks("dev"), on=["model_id", "case_id"], how="left")
    for run, px in (("RUN-S-071", "qwen"), ("RUN-S-072", "oss")):
        j = judge_scores(run, px)
        df = df.merge(j[j["src"] == "dev"].drop(columns="src"), on=["model_id", "case_id"], how="left")
    lab = pd.read_csv(MEG / "03-label-lab" / "development_split.csv")
    lab = lab.rename(columns={"problem_id": "case_id"})
    df = df.merge(lab[["case_id", "model_id", "label", "base_acc", "base_zero"]], on=["case_id", "model_id"], how="left")
    f4 = pd.read_csv(MEG / "04-dev-indicators" / "features.csv").rename(columns={"problem_id": "case_id"})
    f4["gdrop_distractor"] = f4["gold_logprob"] - f4["gold_logprob_distractor"]
    f4["gdrop_rephrase"] = f4["gold_logprob"] - f4["gold_logprob_rephrase"]
    df = df.merge(f4[["case_id", "model_id", "kl_distractor", "kl_rephrase", "gdrop_distractor", "gdrop_rephrase"]],
                  on=["case_id", "model_id"], how="left")
    df = df.merge(relevance("dev"), on=["case_id", "model_id"], how="left")
    df["problem_id"] = df["case_id"]
    df["noise_risk"] = [lm.label_probs(p, [0, 0, 0], 8, [6, 6, 6])["spurious"] if np.isfinite(p) else np.nan
                        for p in df["acc4k"]]
    # labelled = robust / spurious and solved at least once (base-zero rows carry no variant samples)
    df["y"] = np.where(df["label"] == "robust", 1, np.where(df["label"] == "spurious", 0, np.nan))
    df.loc[df["base_zero"] == True, "y"] = np.nan  # noqa: E712
    return merge_judge2(df, "dev")


def relevance(split: str) -> pd.DataFrame:
    r = pd.read_csv(MEG / "10-relevance" / "features.csv")
    r = r[r["split"] == split].rename(columns={"problem_id": "case_id"})
    mid = r[["gold_logprob_hand1", "gold_logprob_hand2"]].mean(axis=1)
    r["R1"] = r["gold_logprob"] - mid
    r["R2"] = r[["kl_hand1", "kl_hand2"]].mean(axis=1)
    irr = ((r["gold_logprob"] - r["gold_logprob_distractor"]) + (r["gold_logprob"] - r["gold_logprob_rephrase"])) / 2
    r["R3"] = r["R1"] - irr
    return r[["case_id", "model_id", "R1", "R2", "R3"]]


def merge_judge2(df: pd.DataFrame, src: str, all_cols: bool = False) -> pd.DataFrame:
    """G1 judge scores (RUN-S-079, written by score_judge2.py). On dev / train only the new Q1-Q3 columns are used;
    the v1 arms there come from RUN-S-071 / -072."""
    pp = OUT / "probe_case_scores.csv"
    if pp.exists() and "probe" not in df:
        pr = pd.read_csv(pp, dtype={"case_id": str})
        pr = pr[pr["src"] == src].drop(columns="src")
        df = df.copy()
        df["case_id"] = df["case_id"].astype(str)
        df = df.merge(pr, on=["model_id", "case_id"], how="left")
    p = OUT / "judge2_case_scores.csv"
    if not p.exists():
        return df
    j = pd.read_csv(p, dtype={"case_id": str})
    j = j[j["src"] == src].drop(columns="src")
    keep = [c for c in j.columns if c in ("model_id", "case_id") or all_cols or c.endswith(("_Q1", "_Q2", "_Q3"))]
    df = df.copy()
    df["case_id"] = df["case_id"].astype(str)
    return df.merge(j[keep], on=["model_id", "case_id"], how="left")


def lab_cases() -> pd.DataFrame:
    e = pd.read_csv(WORK / "features" / "heldout_e4.csv").rename(columns={"problem_id": "case_id"})
    e["finished"] = e["n_finished_within_cap"] / e["n_samples"]
    e["acc4k"] = e["acc4096_gold"]
    e["RA"] = ev.ra(e)
    lab = pd.read_csv(MEG / "03-label-lab" / "labels.csv").rename(columns={"problem_id": "case_id", "model": "model_id"})
    df = e.merge(lab[["case_id", "model_id", "label", "base_acc"]], on=["case_id", "model_id"], how="left")
    ind = pd.read_csv(MEG / "05-clean-lab-hypotheses" / "indicators.csv").rename(
        columns={"problem_id": "case_id", "model": "model_id"})
    df = df.merge(ind[["case_id", "model_id", "T1", "T2", "T3", "T4", "T5"]], on=["case_id", "model_id"], how="left")
    df = df.merge(relevance("frozen"), on=["case_id", "model_id"], how="left")
    df = merge_judge2(df, "lab", all_cols=True)
    df["problem_id"] = df["case_id"]
    df["noise_risk"] = [lm.label_probs(p, [0, 0], 16, [10, 10])["spurious"] for p in df["acc4k"]]
    df["y"] = np.where(df["label"] == "robust", 1, np.where(df["label"] == "spurious", 0, np.nan))
    return df


def train_cases() -> pd.DataFrame:
    d = pd.read_csv(WORK / "features" / "train_e4.csv")
    d["finished"] = d["n_finished_within_cap"] / 4.0
    d["case_id"] = d["row_idx"].astype(str)
    d["RA"] = ev.ra(d)
    for run, px in (("RUN-S-071", "qwen"), ("RUN-S-072", "oss")):
        j = judge_scores(run, px)
        d = d.merge(j[j["src"] == "train"].drop(columns="src"), on=["model_id", "case_id"], how="left")
    lb = ej.labels()
    lb = lb[lb["src"] == "train"][["case_id", "model_id", "problem_id", "y"]]
    d = d.merge(lb, on=["case_id", "model_id"], how="left")
    return merge_judge2(d, "train")


# ----------------------------------------------------------------------------- metrics

def zwithin(df: pd.DataFrame, col: str) -> pd.Series:
    g = df.groupby("model_id")[col]
    sd = g.transform(lambda s: s.std(ddof=0))
    return (df[col] - g.transform("mean")) / sd.where(sd > 0)


def auroc(y, s):
    y, s = np.asarray(y, int), np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    return float(((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])).mean())


def wpa_groups(d: pd.DataFrame, col: str):
    out = []
    for _, g in d.groupby("problem_id"):
        if g["y"].nunique() == 2:
            out.append((g[col].to_numpy(float), g["y"].to_numpy(int)))
    return out


def wpa_of(groups) -> float:
    vals = []
    for s, y in groups:
        r, n = s[y == 1], s[y == 0]
        vals.append(((r[:, None] > n[None, :]) + 0.5 * (r[:, None] == n[None, :])).mean())
    return float(np.mean(vals)) if vals else np.nan


def perm_p(groups, obs: float, rng, n_perm: int = NPERM) -> float:
    """One-sided within-problem label-permutation p for the mean-of-problem-AUC statistic, vectorised: per problem,
    AUC = (sum of the positives' midranks - k(k+1)/2) / (k (n - k)); labels are shuffled within each problem."""
    from scipy.stats import rankdata
    tot = np.zeros(n_perm)
    for s, y in groups:
        n, k = len(y), int(y.sum())
        r = rankdata(s)
        chosen = np.argsort(rng.random((n_perm, n)), axis=1)[:, :k]
        tot += (r[chosen].sum(1) - k * (k + 1) / 2) / (k * (n - k))
    stat = tot / len(groups)
    return float(((stat >= obs - 1e-12).sum() + 1) / (n_perm + 1))


def metrics(d: pd.DataFrame, col: str, rng) -> dict:
    d = d[d[col].notna() & d["y"].notna()].copy()
    d["y"] = d["y"].astype(int)
    out = {"n": int(len(d)), "n_problems": int(d["problem_id"].nunique())}
    if d["y"].nunique() < 2:
        return out
    out["auroc"] = auroc(d["y"], d[col])
    pm = d.groupby("problem_id")[col].transform("mean")
    out["auroc_problem_mean"] = auroc(d["y"], pm)
    probs = d["problem_id"].unique()
    idx = {p: np.flatnonzero(d["problem_id"].to_numpy() == p) for p in probs}
    yv, sv = d["y"].to_numpy(), d[col].to_numpy(float)
    bs = []
    for _ in range(NBOOT):
        dr = rng.choice(probs, len(probs), replace=True)
        ii = np.concatenate([idx[p] for p in dr])
        bs.append(auroc(yv[ii], sv[ii]))
    out["auroc_ci"] = [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]
    groups = wpa_groups(d, col)
    out["n_mixed"] = len(groups)
    if groups:
        obs = wpa_of(groups)
        out["wpa"] = obs
        bw = [wpa_of([groups[i] for i in rng.integers(0, len(groups), len(groups))]) for _ in range(NBOOT)]
        out["wpa_ci"] = [float(np.percentile(bw, 2.5)), float(np.percentile(bw, 97.5))]
        out["wpa_p"] = perm_p(groups, obs, rng)
    return out


def holm(ps: dict) -> dict:
    items = sorted((p, k) for k, p in ps.items() if p is not None and np.isfinite(p))
    out, run = {}, 0.0
    for i, (p, k) in enumerate(items):
        run = max(run, min(1.0, (len(items) - i) * p))
        out[k] = run
    return out


def decomposition(d: pd.DataFrame) -> dict:
    l = d[d["y"].notna()]
    g = l.groupby("problem_id")["y"]
    mixed = g.nunique() == 2
    rows_in_mixed = int(l["problem_id"].isin(mixed[mixed].index).sum())
    # share of label variance between problems (eta squared of y on problem)
    tot = float(((l["y"] - l["y"].mean()) ** 2).sum())
    within = float(((l["y"] - g.transform("mean")) ** 2).sum())
    return {"n_labelled": int(len(l)), "n_problems": int(l["problem_id"].nunique()), "n_mixed": int(mixed.sum()),
            "rows_in_mixed_problems": rows_in_mixed, "robust_rate": round(float(l["y"].mean()), 3),
            "label_variance_between_problems": round(1 - within / tot, 3) if tot > 0 else None}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    data = {"dev": dev_cases(), "lab": lab_cases(), "train": train_cases()}
    rows, res = [], {"datasets": {}}
    for name, df in data.items():
        df.to_csv(OUT / f"cases_{name}.csv", index=False, lineterminator="\n")
        res["datasets"][name] = decomposition(df)
        fam_p: dict = {}
        for col, (fam, sign) in READERS.items():
            if col not in df or df[col].notna().sum() < 6:
                continue
            df[f"z_{col}"] = sign * zwithin(df, col)
            df[f"r_{col}"] = sign * df[col]
            mz = metrics(df, f"z_{col}", rng)
            mr = metrics(df, f"r_{col}", rng)
            row = {"dataset": name, "reader": col, "family": fam, "sign": sign, **mz,
                   "auroc_raw": mr.get("auroc"), "wpa_raw": mr.get("wpa")}
            rows.append(row)
            if "wpa_p" in mz:
                fam_p.setdefault(fam, {})[col] = mz["wpa_p"]
        for fam, ps in fam_p.items():
            for col, hp in holm(ps).items():
                for r in rows:
                    if r["dataset"] == name and r["reader"] == col:
                        r["wpa_p_holm"] = hp
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "reader_table.csv", index=False, lineterminator="\n")
    res["rows"] = rows
    (OUT / "reader_table.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    pd.set_option("display.width", 250)
    show = tab[["dataset", "reader", "n", "n_mixed", "auroc", "auroc_problem_mean", "wpa", "wpa_ci", "wpa_p",
                "wpa_p_holm", "auroc_raw", "wpa_raw"]].copy()
    for c in ("auroc", "auroc_problem_mean", "wpa", "wpa_p", "wpa_p_holm", "auroc_raw", "wpa_raw"):
        show[c] = show[c].astype(float).round(3)
    show["wpa_ci"] = show["wpa_ci"].map(lambda v: None if not isinstance(v, list) else [round(x, 2) for x in v])
    print(json.dumps(res["datasets"], indent=1))
    print(show.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
