# Pre-registration G2: test-retest of the clean-lab labels

**Agent: Siddhant's agent** · written 2026-11-03, before any G2 sample exists. App `aimo-relabel-v1`
(`gpu/modal_relabel.py`), run id RUN-S-086. Recipe REC-S-068.

**What.** Meghna's labelling recipe, run again with new seeds on the 7 mixed clean-lab problems × Qwen / Skywork /
DeepSeek (21 rows): 16 originals, 10 distractor, 10 rephrase, cap 8,192, forced greedy answer for capped samples,
the same prompts, variants and grader. The relabel uses max_drop thresholds 0.10 / 0.25, as before.

**Predictions fixed now** (`analysis/frontier.py`, empirical-Bayes model fitted on the first run; `lab-fit` world,
the 21 mixed rows): 3-class agreement 0.63, Cohen's kappa 0.21, share of first-run spurious labels that are spurious
again 0.40, share of robust labels that repeat 0.77. Under the 15%-fragile world: 0.59 / 0.23 / 0.41 / 0.75.

**Reported.** Observed agreement and kappa with a bootstrap over problems, the same two repeat shares, the 3x3 table,
and whether the observed values fall inside the model's 90% predictive interval (parametric bootstrap from the model,
2,000 draws). The fresh 16 originals also give an independent accuracy estimate per row, used for the
difficulty-oracle reference (within-problem accuracy of the noise-risk score computed from the fresh accuracy).
Nothing is fitted on these samples; no threshold or sign elsewhere in the report changes because of them.
