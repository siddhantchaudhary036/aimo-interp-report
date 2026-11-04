"""Appendix reader table (LaTeX) from writeup/out/reader_table.csv. **Agent: Siddhant's agent** (2026-11-03)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

WU = Path(__file__).resolve().parent.parent
t = pd.read_csv(WU / "out" / "reader_table.csv")
NAMES = {"agree": "answer agreement", "wait": "hesitation (wait/1k)", "ansminp": "min answer-token prob.",
         "tailconf": "tail confidence", "finished": "finished in cap", "t5": "premature commitment",
         "RA": "RA (shipped, small-v3-1)", "oss_V": "V (shipped, small-j1)", "probe": "linear probe",
         "noise_risk": "noise risk of acc.", "acc4k": "independent accuracy (K4)"}


def fmt(x, d=2):
    return "--" if pd.isna(x) else f"{x:.{d}f}"


rows = []
for fam, g in t[t["dataset"] != "train"].groupby("family", sort=False):
    for reader, h in g.groupby("reader", sort=False):
        r = {d: h[h["dataset"] == d].iloc[0] if (h["dataset"] == d).any() else None for d in ("dev", "lab")}
        tr = t[(t["dataset"] == "train") & (t["reader"] == reader)]
        cells = []
        for d in ("dev", "lab"):
            x = r[d]
            if x is None:
                cells += ["--", "--", "--"]
            else:
                ci = x["wpa_ci"] if isinstance(x["wpa_ci"], str) else ""
                ci = "[" + ", ".join(f"{float(v):.2f}" for v in ci.strip("[]").split(",")) + "]" if ci else ""
                cells += [fmt(x["auroc"]), f"{fmt(x['wpa'])} {ci}", fmt(x.get("wpa_p_holm"))]
        cells.append(fmt(tr["auroc"].iloc[0]) if len(tr) else "--")
        name = NAMES.get(reader, reader.replace("_", r"\_"))
        rows.append(f"{fam.replace('&', r'\&')} & {name} & " + " & ".join(cells) + r" \\")
body = "\n".join(rows)
tex = r"""{\scriptsize
\setlength{\tabcolsep}{3pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{llcccccccc}
\toprule
 & & \multicolumn{3}{c}{dev (leaked, 20 mixed)} & \multicolumn{3}{c}{clean lab (7 mixed)} & train \\
family & reader & AUROC & WPA [95\%] & Holm & AUROC & WPA [95\%] & Holm & AUROC \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}}
"""
(WU / "paper" / "reader_table.tex").write_text(tex, encoding="utf-8")
print(f"{len(rows)} rows; tests with WPA: dev {int(t[(t.dataset=='dev') & t.wpa.notna()].shape[0])}, "
      f"lab {int(t[(t.dataset=='lab') & t.wpa.notna()].shape[0])}")
