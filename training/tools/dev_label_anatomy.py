"""Dev-split label anatomy: how much of robust/spurious is the model's own solve rate plus sampling noise.

Development-only use (corrections log 2026-10-12): descriptive statistics that compare oracle indicators.
Nothing here is fit, tuned or shipped. Run: .venv\\Scripts\\python.exe SIDDHANT_WORK/tools/dev_label_anatomy.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEV = ROOT / "MEGHNA_WORK/experiments/03-label-lab/development_split.csv"
N_BASE, N_VAR, N_FAM = 8, 6, 3  # dev split: base acc in eighths, each variant family in sixths, 3 families
ROBUST_MAX, SPUR_MIN = 0.10, 0.25


def wpa(df: pd.DataFrame, col: str) -> tuple[float, int]:
    """Within-problem paired accuracy: robust row scores higher than spurious row; ties count 0.5."""
    accs = []
    for _, g in df.groupby("problem_id"):
        r, s = g.loc[g.y == 1, col].to_numpy(float), g.loc[g.y == 0, col].to_numpy(float)
        if len(r) and len(s):
            accs.append(((r[:, None] > s[None, :]) + 0.5 * (r[:, None] == s[None, :])).mean())
    return float(np.mean(accs)), len(accs)


def auroc(y: np.ndarray, x: np.ndarray) -> float:
    pos, neg = x[y == 1], x[y == 0]
    return float(((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])).mean())


def noise_sim(p: float, n_sims: int = 200_000, seed: int = 1) -> tuple[float, float]:
    """A model with the SAME accuracy p on the original and every variant (truly robust).
    Returns (share labelled spurious among labelled, share dropped as in-band)."""
    rng = np.random.default_rng(seed)
    base = rng.binomial(N_BASE, p, n_sims) / N_BASE
    var = rng.binomial(N_VAR, p, (n_sims, N_FAM)) / N_VAR
    drop = base - var.min(axis=1)
    keep = base > 0
    spur, rob = keep & (drop >= SPUR_MIN - 1e-9), keep & (drop <= ROBUST_MAX + 1e-9)
    return float(spur.sum() / max(spur.sum() + rob.sum(), 1)), float((keep & ~spur & ~rob).sum() / keep.sum())


def main() -> None:
    d = pd.read_csv(DEV)
    lab = d[(~d.base_zero) & d.label.isin(["robust", "spurious"])].copy()
    lab["y"] = (lab.label == "robust").astype(int)
    lab["finished"] = 1.0 - lab.truncated_rate
    print(f"labelled rows {len(lab)} (robust {lab.y.sum()}, spurious {(1 - lab.y).sum()}), "
          f"problems {lab.problem_id.nunique()}")
    for col in ("base_acc", "finished"):
        w, n = wpa(lab, col)
        print(f"{col:9s}: AUROC {auroc(lab.y.to_numpy(), lab[col].to_numpy(float)):.3f}, "
              f"WPA {w:.3f} on {n} mixed problems")
    print("robust share by base_acc:",
          lab.groupby("base_acc").y.agg(["mean", "size"]).round(2).to_dict("index"))
    print("truly-robust model, labelled spurious by chance (share of labelled; share dropped in-band):")
    for p in (0.3, 0.5, 0.7, 0.8, 0.9, 1.0):
        s, b = noise_sim(p)
        print(f"  p={p:.1f}: spurious {s:.2f}, in-band {b:.2f}")


if __name__ == "__main__":
    main()
