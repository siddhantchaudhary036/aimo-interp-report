# Pre-registration G1: trace readers on the clean lab (report)

**Agent: Siddhant's agent** · written 2026-11-03, before any G1 output exists (RUN-S-079 judge, RUN-S-080 states).
Recipe REC-S-068. Labels: Meghna's `labels.csv` (clean lab, non-leaked, 26 problems × Qwen/Skywork/DeepSeek, 57
labelled rows, 7 mixed problems). Traces: our RUN-S-063 E1 traces of the same problems (K4 × 4,096, gold-scored).
The development split is used only for comparisons and is never fitted on (corrections log 2026-10-12).

## Readers (direction: higher = more robust)
- **V** = mean over the 4 samples of (S1 + S2)/2 from gpt-oss-120b, the exact small-j1 rule (frozen prompts).
  Frozen rule check: robust iff V ≥ 0.1198 (τ from train only).
- **J10 / Jp / Jx**, the judge v1 arms (degenerate drop rule not applied; all questions kept), for both judges.
- **Q2** robustness asked directly, mean P(yes) over samples. **Q1** correctness, mean P(yes) over samples
  (a judge's estimate of the case's accuracy). **Q3** problem-only difficulty, P(yes).
- **PROBE** = mean over the 4 samples of a target-model linear probe's P(correct). Fixed design: state at
  generated position 4,096, depth 0.50, standardised, logistic regression C = 1.0, class-balanced, fit per model on
  clean-lab samples only, leave-one-problem-out. Other positions and depths are report-only.

## Primary tests
1. **Positive control (H2).** Per-sample AUROC against gold correctness (forced answer at 4,096) for Q1 (each
   judge) and PROBE, on clean-lab samples (312); 95% bootstrap over problems. Q1 on dev samples is report-only.
   Pass: AUROC ≥ 0.70 with CI above 0.5.
2. **Within-problem robustness (H3).** Within-problem pairwise accuracy on the 7 mixed clean-lab problems, readers
   z-scored within model on all 78 lab cases, ties 0.5. Family: {V, Q2 (gpt-oss), Q2 (Qwen), Q1 (gpt-oss), PROBE},
   Holm across the 5. Survival: WPA > 0.5, 95% problem-bootstrap CI excluding 0.5, Holm p < 0.05 (Meghna's rule).
   The pre-registered expectation is **no survivor** (H3); a survivor is reported as the positive result.
3. **Frozen small-j1 rule** on the 57 labelled lab rows: accuracy and balanced accuracy vs always-true and the
   frozen small-v3-1 RA rule (τ 0.3886). Report-only (no gate).

## Report-only
- Problem-identity share: fraction of each reader's variance explained by problem (eta squared) and AUROC of the
  problem mean.
- Pooled lab + dev WPA for V, Q1, Q2 (dev flagged leaked; 27 mixed problems).
- Ceiling: expected WPA of an oracle that knows the true label, under the empirical-Bayes label model of
  `analysis/label_mechanics.py` (computed before G1).

No question wording, position, depth, sign or threshold above is changed after outputs arrive.
