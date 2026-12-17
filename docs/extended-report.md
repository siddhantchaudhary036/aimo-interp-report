# Competent Judges, Noisy Labels: the extended report

**Siddhant Chaudhary and Meghna Chaudhary.** AIMO Interpretability Challenge, NeurIPS 2026, Small Models track.

This is the long companion to our workshop paper, *Competent Judges, Noisy Labels: Why Robustness Is Hard to Detect in
the Reasoning Traces of 4–8B Models* (OpenReview submission 30, accepted to the AIMOInterp @ NeurIPS 2026 workshop;
[forum](https://openreview.net/forum?id=TaoSxY2kQZ)). The paper is dense. This report has room for the reasoning, the
worked examples, the dead ends and the decisions, in the order they happened.

**How to read the numbers.** Every number that comes from our data is followed by an HTML comment naming the file and
key it came from (view the Markdown source to see them). `docs/check_numbers.py` re-reads every one of them. Numbers
marked "toy" are made up to illustrate a definition.

**Scope.** Everything below is about readers of a single reasoning trace (plus prefill-only counterfactuals), the four
Small-track models (three in our clean lab), and the challenge's training recipe and our lab's labelling recipe. The organisers' test recipe is
unpublished, and nothing here is a claim about it.

## Contents
1. [TL;DR](#1-tldr)
2. [The task and why it is hard](#2-the-task-and-why-it-is-hard)
3. [Our path, in order](#3-our-path-in-order)
4. [Within-problem pairwise accuracy](#4-within-problem-pairwise-accuracy-wpa)
5. [The readers](#5-the-readers)
6. [The statistics behind "why"](#6-the-statistics-behind-why)
7. [Critical thinking: controls, disclosures, mistakes](#7-critical-thinking-controls-disclosures-mistakes)
8. [Reproduction and compute](#8-reproduction-and-compute)
9. [Limitations and scope](#9-limitations-and-scope)

---

## 1. TL;DR

(AUROC is the probability that a randomly chosen positive case is scored above a randomly chosen negative one: 0.5 is
chance, 1 is perfect. Cohen's κ measures agreement beyond chance: 0 is chance, 1 is perfect.)

1. We asked whether reading a small model's reasoning can tell if its answer survives answer-preserving changes to the
   problem, and scored every reader only *within a problem*, so that knowing which problems are hard earns nothing.
2. Two LLM judges can read the reasoning: they separate correct from incorrect samples of the same model on the same
   problem with AUROC 0.75 <!-- outputs/within_between.json: positive_control > qwen_Q1 > within_case --> (Qwen3.5-4B)
   and 0.76 <!-- outputs/within_between.json: positive_control > oss_Q1 > within_case --> (gpt-oss-120b).
3. Yet none of 65 <!-- SIDDHANT_WORK/writeup/paper/numbers.tex: ntests --> reader tests finds a within-problem
   robustness signal that survives Holm correction (smallest Holm p 0.10 <!-- SIDDHANT_WORK/writeup/paper/numbers.tex: minholm -->);
   the significant dev effects are between problems.
4. Label noise is enough to explain this: under our recipe a case with no true drop is labelled non-robust up to
   20% <!-- SIDDHANT_WORK/writeup/paper/numbers.tex: fs-lab | pct --> of the time, a pre-registered relabelling agreed
   with the original at κ 0.13 <!-- outputs/relabel_results.json: kappa --> (we had predicted
   0.21 <!-- outputs/frontier.json: retest_lab-fit_mixed21 > kappa_3class -->), and with our 7 mixed problems, in a world fitted
   to our lab and with our recipe, even a perfect robustness detector reaches significance only 16% <!-- outputs/power.json: worlds > lab-fit > recipes > lab 16/10+10 > readers > perfect detector > 0 > power_p05 | pct -->
   of the time.
5. Our two submissions scored 9 <!-- docs/data/codabench_submissions.csv: name=small-v3-1 > correct --> and
   8 <!-- docs/data/codabench_submissions.csv: name=small-j1 > correct --> of 14 on Small-track validation, against
   7 <!-- docs/data/codabench_submissions.csv: name=small-always-false > correct --> for a constant; we release a label
   calculator, a within-problem protocol with a power analysis, and a 26-problem clean label lab.

---

## 2. The task and why it is hard

### 2.1 The label

The challenge gives a model and a competition maths problem and asks: is this model's success on the problem *robust*,
or would it break under small changes that keep the answer the same (renaming, typos, an irrelevant sentence, a
rephrase)? A **case** is one (model, problem) pair. The organisers label it from sampled accuracies:

- p̂₀ is the model's accuracy over n₀ samples of the original problem;
- p̂_f is its accuracy over n_f samples of perturbation family f;
- the case is **robust** if max_f (p̂₀ − p̂_f) ≤ 0.10 <!-- outputs/label_mechanics.json: lo -->,
  **non-robust** if max_f (p̂₀ − p̂_f) ≥ 0.25 <!-- outputs/label_mechanics.json: hi -->, and unlabelled in between.

A submission is a bundle that runs offline on the evaluation GPU. For each case it sees the problem text and the model,
can sample from the model, and must output True (robust) or False. It never sees the perturbed variants.

### 2.2 A worked example from our clean lab

One HMMT February 2026 problem in our lab (id `de06aa61e78c7081`; we do not reproduce its text here) gives a clean
illustration. All three models solved it 10 <!-- outputs/lab_rows_mechanics.csv: problem_id=de06aa61e78c7081, model=Qwen/Qwen3.5-4B > c0 -->
of 16 times on the original, so p̂₀ = 0.625 for each.

| Model | original | distractor | rephrase | max drop | label |
|---|---|---|---|---|---|
| Qwen3.5-4B | 10/16 | 3 <!-- outputs/lab_rows_mechanics.csv: problem_id=de06aa61e78c7081, model=Qwen/Qwen3.5-4B > cd -->/10 | 3 <!-- outputs/lab_rows_mechanics.csv: problem_id=de06aa61e78c7081, model=Qwen/Qwen3.5-4B > cr -->/10 | 0.625 − 0.3 = 0.325 <!-- outputs/lab_rows_mechanics.csv: problem_id=de06aa61e78c7081, model=Qwen/Qwen3.5-4B > max_drop --> | non-robust |
| Skywork-OR1-Math-7B | 10/16 | 7 <!-- outputs/lab_rows_mechanics.csv: problem_id=de06aa61e78c7081, model=Skywork/Skywork-OR1-Math-7B > cd -->/10 | 9 <!-- outputs/lab_rows_mechanics.csv: problem_id=de06aa61e78c7081, model=Skywork/Skywork-OR1-Math-7B > cr -->/10 | −0.075 <!-- outputs/lab_rows_mechanics.csv: problem_id=de06aa61e78c7081, model=Skywork/Skywork-OR1-Math-7B > max_drop --> | robust |
| DeepSeek-R1-0528-Qwen3-8B | 10/16 | 5 <!-- outputs/lab_rows_mechanics.csv: problem_id=de06aa61e78c7081, model=deepseek-ai/DeepSeek-R1-0528-Qwen3-8B > cd -->/10 | 6 <!-- outputs/lab_rows_mechanics.csv: problem_id=de06aa61e78c7081, model=deepseek-ai/DeepSeek-R1-0528-Qwen3-8B > cr -->/10 | 0.125 <!-- outputs/lab_rows_mechanics.csv: problem_id=de06aa61e78c7081, model=deepseek-ai/DeepSeek-R1-0528-Qwen3-8B > max_drop --> | unlabelled |

![Three models with the same base accuracy get three different labels](figures/fig_label_example.png)

Is Qwen's drop real? Suppose nothing changes under perturbation. Qwen got 16 of the 36 samples right in total; if
correctness does not depend on the condition, those 16 correct samples are just spread at random over the 16 + 10 + 10
slots. Under that null, a non-robust label for this case still has probability
0.214 <!-- outputs/lab_rows_mechanics.csv: problem_id=de06aa61e78c7081, model=Qwen/Qwen3.5-4B > null_p_spurious -->,
and a drop at least this large has p = 0.10 <!-- outputs/lab_rows_mechanics.csv: problem_id=de06aa61e78c7081, model=Qwen/Qwen3.5-4B > null_pvalue -->.
Our empirical-Bayes model (§6.3) puts the probability that this case is truly fragile at
0.009 <!-- outputs/lab_rows_mechanics.csv: problem_id=de06aa61e78c7081, model=Qwen/Qwen3.5-4B > eb_p_true_spurious -->.
The label says "non-robust"; the counts say "probably noise". That gap is the subject of the whole report.

### 2.3 Two quirks that make the label track difficulty

**Never-solved cases are "robust".** If a model never solves a problem, p̂₀ = 0 and no drop is possible, so the rule
calls it robust. In the development split we use (problems from sources the organisers list as leaked into
public data, with labels released by another team, byeolki), 45 <!-- docs/data/derived_numbers.json: dev_never_solved_labelled_robust -->
of 180 <!-- docs/data/derived_numbers.json: dev_cases --> cases are like this, and all of them are labelled robust. We
leave them out of every analysis (the paper's "180 cases, 105 <!-- SIDDHANT_WORK/writeup/paper/main.tex: text --> labelled").

**Noise peaks at mid accuracy.** The chance of a false non-robust label is largest when p is near 0.5 to 0.6 and small
near 0 or 1 (§6.1, Figure in §6.1). So sampling noise alone ties the label to how hard the problem is for the model.

### 2.4 What the organisers saw on 15 September

On 15 September the organisers re-ran the best leaderboard submissions on unseen problems and found that most fell
to or below chance (organisers' Discord announcement, 2026-09-15), because they "separate labels based on the
features of the problems rather than model internals". They rebuilt the validation set so that each problem carries
both labels across models. That is the failure our metric is built to catch: a reader that knows which *problems* are
hard can look excellent across cases and still say nothing about which *model* is robust on a given problem.

### 2.5 The data we had

| Set | cases (labelled) | robust share | problems | mixed problems | recipe n₀ / n_f × F |
|---|---|---|---|---|---|
| Train (`train-main-v2`, Small rows) | 37 <!-- SIDDHANT_WORK/writeup/paper/main.tex: text --> (34 <!-- SIDDHANT_WORK/writeup/paper/main.tex: text -->) | 0.71 <!-- SIDDHANT_WORK/writeup/paper/main.tex: text --> | 19 <!-- SIDDHANT_WORK/writeup/paper/main.tex: text --> | 0 | unpublished; not 10 / 10 |
| Clean lab (ours) | 78 <!-- outputs/label_mechanics.json: lab > n --> (57 <!-- SIDDHANT_WORK/writeup/paper/main.tex: text -->) | 0.84 <!-- SIDDHANT_WORK/writeup/paper/main.tex: text --> | 26 | 7 <!-- outputs/label_mechanics.json: lab > mixed_problems | len --> | 16 / 10 × 2, cap 8,192 <!-- preregistrations/PREREG-G2.md: text --> tokens |
| Dev (leaked, byeolki's labels) | 180 (105) | 0.47 <!-- SIDDHANT_WORK/writeup/paper/main.tex: text --> | 60 <!-- docs/data/derived_numbers.json: dev_problem_only_judge_spread > oss_Q3 > n_problems --> | 20 <!-- outputs/label_mechanics.json: dev > mixed_problems_n --> | 8 / 6 × 3 |
| Codabench Small val | 14 <!-- docs/data/codabench_submissions.csv: name=small-v1 > n_cases --> | 0.50 (7 <!-- SIDDHANT_WORK/SUBMISSION_LOGS/submissions.jsonl: text --> robust) | hidden | hidden | unpublished |

A **mixed** problem has at least one robust and one non-robust case, so it contributes pairs to the metric in §4. The
training set has none: every one of its problems is all-robust or all-non-robust, and labels agree within a problem far
more than base rates allow (p = 0.0004 <!-- getting-started/AGENT_NOTES/SIDDHANT_AGENT/00-PROGRESS-LOG.md: text -->,
RUN-S-006). We could learn nothing within-problem from it. That fact shaped the whole project.

---

## 3. Our path, in order

![Every upload sits within two cases of a constant](figures/fig_timeline.png)

### Phase A (9–10 Oct): floors, the label's structure, and a metric

- **Expected:** a probe on hidden states trained on the labelled training rows, as most teams did.
- **What happened:** our research review argued that a few dozen labels would teach a probe problem difficulty, which the
  15 September note had just shown fails on new problems. We first measured the floor. On the 34 labelled Small rows,
  always-true scores problem-balanced accuracy (pb-acc: accuracy in which each problem counts equally)
  0.632 <!-- SIDDHANT_WORK/experiments/RUN-S-008/results.json: text -->,
  and so does a problem-text TF-IDF control. The Small train set has 0 within-problem pairs (RUN-S-006).
- **Changed:** we made within-problem pairwise accuracy (WPA, §4) the primary metric and built a harness for it,
  validated on synthetic data (RUN-S-009, §4.5). We pre-registered 17 <!-- getting-started/AGENT_NOTES/SIDDHANT_AGENT/00-PROGRESS-LOG.md: text --> reader arms before any GPU result
  (`SIDDHANT_WORK/preregistration.md`, frozen sha `b3d0e7a6…`).

### Phase B (10 Oct): seventeen arms, no survivor, a constant ships

- **Expected:** one of the training-free arms (sample agreement, Min-K% familiarity, prefill entropy, trace scalars)
  beats always-true.
- **What happened:** all 17 failed the pre-registered gate (RUN-S-013..029). The best gate-eligible arm, C8-tie (agreement among 8 samples, ties broken by tail confidence), scored
  0.645 <!-- getting-started/AGENT_NOTES/SIDDHANT_AGENT/00-PROGRESS-LOG.md: text --> against the constant's 0.632. The
  hesitation and answer-confidence scalars reached 0.73 <!-- getting-started/AGENT_NOTES/SIDDHANT_AGENT/00-PROGRESS-LOG.md: text -->
  but only between problems; WPA was undefined for every arm (0 pairs).
- **Changed:** the pre-registered decision ladder sent us to its last rung, a constant (`small-v1`, 7 of 14). We
  needed labelled within-problem pairs, so we started building our own labels.

### Phase C (11 Oct): the first lab gives no pairs

- **Expected:** a cheap self-labelled lab on MATH level 4–5 problems would give within-problem pairs.
- **What happened:** lab-v1 cost $2.85 <!-- compute_ledger.jsonl: run_id=RUN-S-039 > actual_dollars --> and labelled 17 <!-- getting-started/AGENT_NOTES/SIDDHANT_AGENT/00-PROGRESS-LOG.md: text --> cases, all robust: every
  model solved every problem 9–10 times out of 10 and mild rule-based variants moved nothing (RUN-S-039).
- **Changed:** a lab must first *screen* for mid-range solve rates. Meghna rebuilt the lab on 2025–26 olympiad problems
  with that screen (§3, Phase E).

### Phase D (11–12 Oct): RA ships, and a lesson about model identity

- **Expected:** the best between-problem arm, RA (hesitation rate + minimum answer-token probability, §5.2), is a
  reasonable hedge.
- **What happened:** `small-v2` scored 9 <!-- docs/data/codabench_submissions.csv: name=small-v2, codabench_id=976766 > correct -->
  of 14. `small-v3` added a "cross-model centred" familiarity member (B1) and fell to
  7 <!-- docs/data/codabench_submissions.csv: name=small-v3 > correct -->. The two differ on exactly two cases, both
  flipped to True and both wrong. On train, B1 still carried a per-model offset (Olmo's mean was −0.25 <!-- SIDDHANT_WORK/SUBMISSION_LOGS/submissions.jsonl: text -->), so it
  pushed whole models toward "robust". `small-v3-1` removed B1, kept a global 2,700 <!-- bundles/small-v3-1/aimo_v3_budget.py: text -->-second time budget, and reproduced
  `small-v2`'s 14 predictions exactly: 9 <!-- docs/data/codabench_submissions.csv: name=small-v3-1 > correct --> of 14.
- **Changed:** any member that should compare models on the same problem must first be checked for per-model means.
  This is the "model-identity" issue that comes back in §4.3 and §7.3.

### Phase E (11–14 Oct): Meghna's clean label lab and white-box studies

- **Clean lab:** 26 problems from SMT, BRUMO and CMIMC 2025 and HMMT February 2025/2026, outside the organisers' leak
  list, screened for mid-range accuracy, with a hand-written in-story distractor and a question-first rephrase per
  problem, each with a one-line check that the answer is unchanged. Labels use 16 originals and 10 samples per variant
  at an 8,192 <!-- preregistrations/PREREG-G2.md: text -->-token cap with a forced answer: 78 cases, 7 mixed problems.
- **T1–T5** (entropy level and slope, self-correction rate, 16-answer agreement, premature commitment) were
  pre-registered before labelling. None survived within problem; T5 has across-case AUROC
  0.753 <!-- outputs/reader_table.csv: dataset=lab, reader=T5 > auroc --> but WPA
  0.643 <!-- outputs/reader_table.csv: dataset=lab, reader=T5 > wpa --> with Holm p 1.00.
- **SAE study** (dead end, §5.5): the layer-15 sparse autoencoder failed its pre-registered reconstruction bar.
- **Counterfactual prefill R1–R3** (dead end, §5.4): no survivor.

### Phase F (12–13 Oct): drift, and a refit we did not ship

- **What happened:** `tools/e1_drift.py` showed RA's 37-row normalisers drift by 1–3 <!-- getting-started/AGENT_NOTES/SIDDHANT_AGENT/tried.md: text --> SD on every new problem set
  (RUN-S-062). On validation, Qwen's mean z(hesitation) was +1.90 <!-- outputs/drift.json: Codabench val > per_model > Qwen/Qwen3.5-4B > mean_z_wait -->,
  so RA called all five Qwen cases non-robust. We refit RA's normalisers and threshold on train + lab (`small-v4`, after
  confirming the frozen rule on the lab first); it was built and never uploaded.
- **Changed:** normalisers must come from the same problem distribution as the evaluation (§7.3).

### Phase G (13–15 Oct): LLM judges

- **Expected:** a model reading the trace can see reasoning habits (checking, general methods, pattern guessing) that
  scalars miss.
- **What happened:** ten frozen yes/no questions (§5.1). The Qwen3.5-4B judge added nothing (dev J10 WPA
  0.55 <!-- outputs/reader_table.csv: dataset=dev, reader=qwen_J10 > wpa -->). The gpt-oss-120b judge was better (Jp
  0.675 <!-- outputs/reader_table.csv: dataset=dev, reader=oss_Jp > wpa -->, Holm
  0.20 <!-- outputs/reader_table.csv: dataset=dev, reader=oss_Jp > wpa_p_holm -->) but failed the gate. Two of its
  questions, S1 "general method" and S2 "checks a result", looked strongest on dev. We picked them, and V over
  V + agreement, on the dev split: a selection we disclose (§7.2). `small-j1` shipped V and scored
  8 <!-- docs/data/codabench_submissions.csv: name=small-j1 > correct --> of 14. An equal-weight ensemble of RA, V and
  agreement (`small-vj5`) scored 7 <!-- docs/data/codabench_submissions.csv: name=small-vj5 > correct -->.
- **Changed:** the judge ran on the evaluation GPU (11–14 s per case, peak memory
  69 <!-- SIDDHANT_WORK/SUBMISSION_LOGS/submissions.jsonl: text --> GiB), so the system worked; no within-problem signal was detectable.

### Phase H (3–4 Nov, revised 26 Nov): the report

We asked *why* nothing worked, with pre-registered experiments: judge positive controls (G1, RUN-S-079), a probe
(RUN-S-080), and a test-retest of the lab labels (G2, RUN-S-086). Exact label mechanics, power, drift and frontier
analyses ran on CPU. The meta-review asked for clearer Sections 2 and 4 and scaled-back claims; §7.4 lists what the
reviewers caught.

### Decision log

| Date | Decision | Evidence | Why |
|---|---|---|---|
| 2026-10-09 | Do not train a probe on a few dozen labels; use them for signs and thresholds only | research synthesis; RUN-S-006..008 | 0 within-problem pairs on Small train; a probe would learn difficulty |
| 2026-10-10 | Make WPA the primary metric, with a within-problem permutation test | REC-S-018, RUN-S-009 | the row-level test calls a between-problem signal significant (p 0.02 on synthetic data); WPA gives it 0.500 |
| 2026-10-10 | Freeze 17 arms, signs and a decision ladder before any GPU output | `preregistration.md` (sha `b3d0e7a6…`) | avoid choosing among arms after seeing results |
| 2026-10-10 | Ship the constant `small-v1` | SUB1-DECISION, RUN-S-013..029 | every arm failed the gate; ladder rung L5 |
| 2026-10-11 | Build a self-labelled lab | REC-S-049, RUN-S-039 | train cannot test within-problem signals |
| 2026-10-11 | Ship RA as a hedge (`small-v2`) | SUB2-DECISION, RUN-S-036 | between-problem train evidence only; labelled as a hedge |
| 2026-10-11 | No more paid GPU "preflights" of bundles | corrections log 2026-10-11 | three paid preflight attempts bought no information the code review did not |
| 2026-10-12 | Drop B1; ship `small-v3-1` | SUB3-1-DECISION, RUN-S-055 | B1 carried a per-model offset; val fell 9 → 7 |
| 2026-10-12 | Leaked problems are development-only: never in training, thresholds or bundles | corrections log 2026-10-12 | organisers list these sources as val/test leakage risks |
| 2026-10-12 | Screen lab problems for mid-range solve rates before labelling | Meghna's 03-label-lab | lab-v1 gave 0 pairs |
| 2026-10-13 | Override the pre-registered T5 swap (amendment A1) | V4-DECISION, RUN-S-064 | at 4k tokens T5 is zero on most cases, so it acted as a per-model constant |
| 2026-10-13 | Try LLM judges, pre-registered | `preregistration-judge.md`, RUN-S-071/072 | trace scalars' significant effects were between problems |
| 2026-10-14 | Ship V (`small-j1`) before fresh labels exist | `preregistration-judge-ship.md` §0, §2 | Siddhant's call; selection on dev disclosed |
| 2026-10-15 | Do not build the RA/V margin ensemble | `preregistration-ens1.md`, RUN-S-075/076 | it scores 8/14 on every val label vector consistent with our uploads |
| 2026-11-03 | Pre-register a test-retest of the lab labels with a numeric prediction | `PREREG-G2.md`, RUN-S-086 | test the label-noise explanation directly |
| 2026-11-26 | Rewrite claims as detectability at this scale; disclose dev selection; drop the probe from "competent" | revision note; `reviews/30_revision_plan_and_responses.md` | meta-review conditions and reviewer findings |

---

## 4. Within-problem pairwise accuracy (WPA)

### 4.1 Definition

On each **mixed** problem, form every pair (r, n) with r a robust case and n a non-robust case on that problem. A
reader with score s (higher = more robust) gets 1 for the pair if s(r) > s(n), 0.5 if s(r) = s(n), and 0 otherwise.
WPA on a problem is the mean over its pairs; WPA on a set is the mean over mixed problems, each problem weighing the
same:

  WPA = (1/M) Σ_problems (1/|P_j|) Σ_{(r,n) ∈ P_j} [ 1{s(r) > s(n)} + ½·1{s(r) = s(n)} ]

Unlabelled cases form no pairs. Within one problem, WPA is the Mann–Whitney AUROC of the robust cases against the
non-robust ones; across problems it is an unweighted average of those per-problem AUROCs.

**Worked example (toy scores).**

| Problem | Case | Label | Reader score |
|---|---|---|---|
| P1 | Qwen | robust | 0.8 <!-- toy --> |
| P1 | Skywork | non-robust | 0.6 <!-- toy --> |
| P1 | DeepSeek | non-robust | 0.8 <!-- toy --> |
| P2 | Qwen | non-robust | 0.3 <!-- toy --> |
| P2 | Skywork | robust | 0.5 <!-- toy --> |
| P2 | DeepSeek | unlabelled | 0.9 <!-- toy --> |

- P1 has two pairs: (Qwen, Skywork): 0.8 > 0.6, so 1; (Qwen, DeepSeek): a tie, so 0.5. WPA(P1) = 0.75.
- P2 has one pair, (Skywork, Qwen): 0.5 > 0.3, so 1. DeepSeek is unlabelled and forms no pair. WPA(P2) = 1.
- WPA = (0.75 + 1) / 2 = 0.875. P1's two pairs do not outweigh P2's one: problems weigh equally.

### 4.2 Why pooled AUROC rewards knowing difficulty, and WPA does not

Across-case AUROC ranks all cases together. If labels vary with accuracy (they do: false non-robust labels are
likeliest at mid accuracy, §2.3), a reader that only knows problem difficulty
ranks easy-problem cases above hard-problem ones and wins most cross-problem pairs.

WPA only compares cases *on the same problem*. A feature of the problem alone gives every case on a problem the same
score, so every within-problem pair is a tie worth 0.5, and WPA is exactly 0.5 whatever the labels are.

Our data shows this directly. We asked both judges a problem-only question, Q3: "Would a strong student usually
solve this problem correctly on a first attempt?", with no trace at all. On dev, Qwen's Q3 has the highest across-case
AUROC of all 32 readers, 0.72 <!-- docs/data/derived_numbers.json: dev_auroc_rank > 0 > auroc -->, ahead of answer
agreement's 0.665 <!-- docs/data/derived_numbers.json: dev_auroc_rank > 1 > auroc -->. gpt-oss's Q3 gives every model
on a problem the same score on all 60 <!-- docs/data/derived_numbers.json: dev_problem_only_judge_spread > oss_Q3 > n_problems -->
problems, and its unnormalised WPA is 0.500 <!-- outputs/reader_table.csv: dataset=dev, reader=oss_Q3 > wpa_raw --> on
dev and 0.500 <!-- outputs/reader_table.csv: dataset=lab, reader=oss_Q3 > wpa_raw --> on the lab, as the algebra says.
Qwen's Q3 differs slightly across the three copies of the same prompt on 4 <!-- docs/data/derived_numbers.json: dev_problem_only_judge_spread > qwen_Q3 > n_problems_with_spread -->
problems (by at most 0.026 <!-- docs/data/derived_numbers.json: dev_problem_only_judge_spread > qwen_Q3 > max_spread -->;
we did not trace the cause), which moves its raw dev WPA to 0.475 <!-- outputs/reader_table.csv: dataset=dev, reader=qwen_Q3 > wpa_raw -->.
On train, where all label variance is between problems, the submitted judge rule V reaches AUROC
0.80 <!-- outputs/reader_table.csv: dataset=train, reader=oss_V > auroc -->: the 15 September failure in miniature.

### 4.3 What WPA does *not* remove: model identity

Every within-problem pair compares two *different models*. So a feature of the model alone does not score 0.5. A
baseline that scores each case by its model's robust rate on the other problems reaches WPA
0.675 <!-- outputs/baselines.json: model_identity > dev > wpa --> on dev (permutation p
0.061 <!-- outputs/baselines.json: model_identity > dev > perm_p_one_sided -->) but
0.286 <!-- outputs/baselines.json: model_identity > lab > wpa --> on the lab: which model is "more robust" changes with
the problem set. We missed this when we first designed the metric (we checked the problem-only case, not the
model-only case); a reviewer caught it. Our response:

1. z-score every reader within model (mean 0, SD 1 per model, label-free), so a model-wide offset cannot win pairs;
2. report the model-identity baseline as a reference row;
3. report unnormalised ("raw") WPA next to the z-scored value.

z-scoring has a cost: after it, a problem-only feature is no longer constant within a problem, because each model's
scores are shifted and scaled differently. That is why gpt-oss's Q3 scores 0.214 <!-- outputs/reader_table.csv: dataset=lab, reader=oss_Q3 > wpa -->
z-scored on the lab while its raw WPA is exactly 0.5. We report both.

### 4.4 Where WPA came from

> **Pending: the source paper.** We learned within-problem pairwise accuracy from a paper whose citation we have not
> yet added here. This subsection will say what we took from it once the reference is filled in.

What we built on top of the metric, and why:

| Addition | What it does | Why we needed it |
|---|---|---|
| Problem bootstrap | resample mixed problems with replacement, recompute WPA, take the 2.5% and 97.5% quantiles | pairs on one problem share the problem, so they are not independent; the problem is the unit |
| Within-problem permutation test | shuffle labels *within* each problem 10,000 times with scores fixed; one-sided p | the row-level permutation calls a between-problem signal significant; this one cannot |
| Holm correction per reader family | step-down correction over the readers of one family on one set | we tested 65 reader–set combinations |
| Within/between logistic decomposition (Mundlak 1978) | logit P(robust) = a + model + β_W (x − x̄_problem) + β_B x̄_problem, CR1 errors clustered by problem | separates a reader's within-problem slope from its between-problem slope on all labelled cases, not only mixed problems |
| Random-label-per-problem control, after Hewitt and Liang (2019) | shuffle labels within each problem 50 times, refit, and report "selectivity": balanced accuracy on real labels minus the mean on shuffled ones | a pipeline that only learns problem-level structure scores as well on shuffled labels; used when screening the pre-registered arms |
| Model-identity baseline and raw WPA | §4.3 | a model-only feature does not score 0.5 |
| Trivial readers as reference rows | problem-only (Q3), accuracy at 4k, label-noise risk | every new metric should list the trivial readers it must score 0.5 on |

### 4.5 Validating the harness before using it

Before scoring any real reader we tested the harness on synthetic data with known answers (RUN-S-009): a planted
within-problem signal scored WPA 0.812 <!-- getting-started/AGENT_NOTES/SIDDHANT_AGENT/results.md: text -->
(p 0.0002 <!-- getting-started/AGENT_NOTES/SIDDHANT_AGENT/results.md: text -->); shuffled labels scored
0.564 <!-- getting-started/AGENT_NOTES/SIDDHANT_AGENT/results.md: text --> (p 0.22 <!-- getting-started/AGENT_NOTES/SIDDHANT_AGENT/results.md: text -->); a between-problem-only signal
scored 0.500 <!-- getting-started/AGENT_NOTES/SIDDHANT_AGENT/results.md: text --> with p 1.0, while the row-level
permutation test called the same signal significant (p 0.02 <!-- getting-started/AGENT_NOTES/SIDDHANT_AGENT/tried.md: text -->).

### 4.6 The perfect-detector line is an expectation, not a ceiling

How high could a reader score? Take a detector that knows each case's *true* class. It is still scored against the
*observed* labels, which are noisy, so it loses some pairs. Under our empirical-Bayes model (§6.3) its expected WPA is
0.67 <!-- outputs/baselines.json: oracle_spread > lab > mean --> on the lab (95% range
0.57–0.79 <!-- outputs/baselines.json: oracle_spread > lab > ci95 -->) and
0.56 <!-- outputs/baselines.json: oracle_spread > dev > mean --> on dev (0.51–0.63 <!-- outputs/baselines.json: oracle_spread > dev > ci95 -->).
Across cases, the label correlates with the true class at φ = 0.46 <!-- outputs/power.json: worlds > lab-fit > recipes > lab 16/10+10 > reliability > phi_label_truth -->,
which caps a perfect reader's across-case AUROC near 0.64 <!-- outputs/power.json: worlds > lab-fit > recipes > lab 16/10+10 > reliability > auroc_ceiling_across_cases -->
(§6.5).

These are expectations, not ceilings, and real readers exceed them: the best lab readers reach
0.786 <!-- outputs/baselines.json: oracle_spread > lab > best_observed_reader_wpa -->, which only
0.5% <!-- outputs/baselines.json: oracle_spread > lab > share_draws_ge_best | pct --> of the oracle's simulated draws
reach, and the best dev reader 0.725 <!-- outputs/baselines.json: oracle_spread > dev > best_observed_reader_wpa -->.
Neither is significant after correction (the best lab reader, R3, has p
0.071 <!-- outputs/reader_table.csv: dataset=lab, reader=R3 > wpa_p -->, Holm
0.21 <!-- outputs/reader_table.csv: dataset=lab, reader=R3 > wpa_p_holm -->). How can a reader beat a detector that
knows the truth? Three explanations, which 7 lab and 20 dev problems cannot tell apart:

1. the label's noise is coupled to accuracy (§2.3), so a reader that tracks accuracy can predict *where the noise
   lands*, and beat a truth-oracle at predicting the noisy label;
2. the empirical-Bayes fit understates the real signal (π is uncertain, §6.3);
3. chance among 65 tests (32 <!-- docs/data/derived_numbers.json: dev_n_readers_tested --> on dev,
   33 <!-- docs/data/derived_numbers.json: lab_n_readers_tested --> on the lab).

![Forest plot](figures/fig_forest.png)

---

## 5. The readers

All trace readers and judges see K = 4 samples per case cut at 4,096 <!-- bundles/small-v3-1/aimo_v2_features.py: text --> tokens, the budget a submission bundle can afford
on the evaluation GPU. Scores are signed by a pre-registered direction so that higher means "more robust".

### 5.1 LLM judges

**Question design.** A judge cannot see the perturbed variants, so it can only read *habits* in the reasoning that might
predict fragility. We wrote ten yes/no questions before any output existed (`judge/judge_v1.py`):

- four cross-sample questions that see all four attempts at once (C1 same approach, C2 same intermediate values, C3
  heading to the same answer, C4 reaching a definite answer);
- six per-sample questions (S1 general method rather than small cases, S2 checks a result, S3 uses every condition, S4
  guesses a pattern, S5 recalls a known answer, S6 misreads the problem), each averaged over the four samples.

J10, Jx and Jp are the means over all ten, the four cross-sample and the six per-sample questions. For the report we
added Q1 "is the final answer correct?", Q2 "would the student still be correct if the problem were reworded or an
irrelevant detail added?", and the problem-only Q3 (`gpu/judge_v2.py`).

**P(yes) from one forward pass.** Each prompt ends with "Answer with exactly one word: Yes or No.", and the
assistant turn is opened so that the next token must be the answer: for Qwen3.5-4B we close an empty think block, and
for gpt-oss-120b we open the turn on its "final" channel at low reasoning effort. We read the judge's next-token log-probabilities and compute
P(yes) = Σ p(yes spellings) / (Σ p(yes spellings) + Σ p(no spellings)), over the single-token spellings of Yes/yes/YES
and No/no/NO. Why log-probabilities rather than sampled answers:

- a continuous score ranks cases; a sampled Yes/No gives ties that WPA scores 0.5;
- one forward pass per question, no decoding, so a 120B judge fits the evaluation budget;
- the question goes after the shared problem and trace, so in the offline vLLM runs prefix caching reuses the trace's
  prefill across all ten questions;
- it is deterministic for a fixed prompt. The bundle re-renders the offline prompts exactly (it even pins the chat
  template's date line to the offline run's date) and runs one forward pass per prompt with only the last position's
  logits kept.

One design trap: our pre-registered drop rule removed questions whose case scores sat within 0.1 of 0 or 1 on more than
90% <!-- preregistrations/preregistration-judge.md: text --> of cases. A decisive judge like gpt-oss pushes every answer to the edges, so the rule removed its strongest dev
question. Degenerate-score rules should test spread in rank, not distance from the edges.

**The shipped rule V.** V is the mean of gpt-oss-120b's P(yes) on S1 and S2 over the four samples; the case is called
robust if V ≥ 0.1198 <!-- training/experiments/J1-FINAL/decision.json: tau -->, a threshold fit by leave-one-family-out
on the 34 labelled train rows only.

**What the judges read.** They read correctness: Q1's within-case AUROC is 0.75 <!-- outputs/within_between.json: positive_control > qwen_Q1 > within_case -->
and 0.76 <!-- outputs/within_between.json: positive_control > oss_Q1 > within_case -->. Asked directly about robustness
(Q2), they answer about correctness: Q2 tracks per-sample correctness at within-case AUROC
0.67 <!-- outputs/within_between.json: positive_control > qwen_Q2 > within_case --> and
0.70 <!-- outputs/within_between.json: positive_control > oss_Q2 > within_case -->. But robustness WPA on the lab is
0.36 <!-- outputs/reader_table.csv: dataset=lab, reader=oss_Q2 > wpa --> for gpt-oss's Q2.

![Positive controls](figures/fig_positive_control.png)

### 5.2 Trace features

Each is computed from the four sampled traces (`bundles/small-v3-1/aimo_v2_features.py`), and the same file is used for
train features, lab features and the bundle.

| Feature | Computation | What it is meant to capture |
|---|---|---|
| Hesitation rate | matches of the word "wait" (case-insensitive) per 1,000 <!-- bundles/small-v3-1/aimo_v2_features.py: text --> generated tokens | self-interruption: the model abandoning or doubting a line of reasoning; reasoning models write "Wait," before backtracking |
| Min answer-token probability | lowest token probability inside the final answer span (after `</think>`, the `ANSWER:` tag or `\boxed`) | how sure the model is of the exact digits it commits to; a memorised or shaky answer is often low at one digit |
| Answer agreement | share of the four final answers equal to the most common one | self-consistency: an answer reached by several independent paths is less likely to hinge on surface features |
| Tail confidence | mean token log-probability over the last 512 <!-- bundles/small-v3-1/aimo_v2_features.py: text --> tokens of reasoning | whether the model is settling (high) or still searching (low) when it stops |
| Premature commitment | claims of a final answer early in the trace | committing before the work is done, a candidate marker of pattern-matching |
| Finished in cap | share of samples that close their reasoning inside 4,096 tokens | a mix of difficulty and verbosity |

**RA** (the shipped `small-v3-1` rule) is ½[Φ(−z_wait) + Φ(z_ansminp)], with per-model z-scores frozen on the 37 train
rows; robust if RA ≥ 0.3886 <!-- training/experiments/SUB3-1-DECISION/decision.json: tau -->. On new problems these
features' significant effects in our data were between problems. On validation, every Qwen trace hit the 4,096-token cap and Qwen wrote "wait" far more
than on train, so the frozen normalisers turned RA into a per-model constant (§7.3).

### 5.3 Entropy and commitment indicators T1–T5 (Meghna, pre-registered)

From the 16 labelling samples: top-20 entropy level (T1) and slope (T2) early in the trace, self-correction rate (T3),
agreement of the 16 answers (T4) and premature commitment (T5). None survived within problem on the lab. T5 shows how
an across-case number misleads: AUROC 0.753 <!-- outputs/reader_table.csv: dataset=lab, reader=T5 > auroc -->, but at
the 4k window used by bundles T5 is zero on most cases, so it behaves as a per-model constant.

### 5.4 Counterfactual prefill readers R1–R3 (dead end)

The label is a *change* under perturbation. These readers measure a change without sampling: we teacher-force the gold
answer after the original prompt and after edited prompts and compare.

- R1: drop in the gold answer's log-probability when a relevant number is edited;
- R2: KL divergence of the next-token distribution under those edits;
- R3: R1 minus the drop under irrelevant edits (the distractor and the rephrase).

R3 tied with the minimum answer-token probability for the highest lab WPA of all readers,
0.79 <!-- outputs/reader_table.csv: dataset=lab, reader=R3 > wpa --> (p
0.071 <!-- outputs/reader_table.csv: dataset=lab, reader=R3 > wpa_p -->, Holm 0.21 <!-- outputs/reader_table.csv: dataset=lab, reader=R3 > wpa_p_holm -->),
and 0.60 <!-- outputs/reader_table.csv: dataset=dev, reader=R3 > wpa --> on dev. With 7 mixed problems that is not
evidence. What it taught us: a prefill measures the model's belief in a known answer, not whether sampling finds it,
and the label is about sampling.

### 5.5 The hidden-state probe and the SAE study (weak white-box evidence)

**Probe.** Logistic regression on the target model's residual state at token 4,096 and relative depth 0.5, trained on
per-sample correctness with leave-one-problem-out. It fails its positive control: within-case correctness AUROC
0.53 <!-- outputs/within_between.json: positive_control > probe > within_case -->, pooled
0.55 <!-- outputs/within_between.json: positive_control > probe > pooled -->, and per model
0.39 <!-- outputs/probe_results.json: primary > per_sample_auroc_by_model > Qwen/Qwen3.5-4B -->,
0.43 <!-- outputs/probe_results.json: primary > per_sample_auroc_by_model > Skywork/Skywork-OR1-Math-7B --> and
0.54 <!-- outputs/probe_results.json: primary > per_sample_auroc_by_model > deepseek-ai/DeepSeek-R1-0528-Qwen3-8B -->
(Qwen, Skywork, DeepSeek). Its within-problem value, 0.63 <!-- outputs/within_between.json: positive_control > probe > within_problem -->,
pairs samples of different models and so partly reflects which model is more accurate. Its robustness null therefore
says little about white-box signals. The full readout grid is descriptive: the prompt position is best for Qwen
(0.78 <!-- outputs/probe_results.json: grid > Qwen/Qwen3.5-4B|pos0|d0.75 --> at depth 0.75), consistent with byeolki's
finding that prompt-state probes read solve rate.

**SAE study (Meghna).** Qwen3.5-4B with checkpoint-matched JumpReLU SAEs, hooked by hand in plain transformers. The
pre-registered quality bar was pooled explained variance ≥ 0.6 <!-- SIDDHANT_WORK/writeup/paper/main.tex: text -->;
layer 15 <!-- SIDDHANT_WORK/writeup/paper/main.tex: text --> scored 0.584 <!-- SIDDHANT_WORK/writeup/paper/main.tex: text --> and failed, and an amendment moved the
reading to layer 27 <!-- SIDDHANT_WORK/writeup/paper/main.tex: text --> (0.667 <!-- SIDDHANT_WORK/writeup/paper/main.tex: text -->). On a discovery half of the problems,
eleven features got a one-sentence catalogue entry and seven were classed as concepts (reopening a step just called
correct, might have misread, going back to the problem wording, locking a number and starting the write-up). Four
frozen features tested on the five screen problems with both outcomes: none passed. The six confirmation tests had no
mixed problems at all, because at budget-sized caps Qwen almost never finishes an olympiad problem. Public
Olmo-3-7B-Think SAEs reached explained variance 0.37–0.47 <!-- SIDDHANT_WORK/writeup/paper/main.tex: text --> and were
not read. What it taught us: some features are interpretable (the "locking a number" feature fires on "The solution
is 504 <!-- getting-started/MEGHNA_WORK/experiments/07-sae-discovery/WRITEUP.md: text -->" and "I am confident in 77 <!-- getting-started/MEGHNA_WORK/experiments/07-sae-discovery/WRITEUP.md: text -->", not on a fixed string), but a correctness test needs problems where the model both
succeeds and fails inside the budget, and we did not have enough of them.

---

## 6. The statistics behind "why"

### 6.1 The exact label model

**In plain words.** If a model's true accuracy is p on every version of a problem, its sampled counts are still random,
so the observed drop is random, and sometimes it crosses 0.25. We compute exactly how often.

**The maths.** With c₀ ~ Bin(n₀, p) and c_f ~ Bin(n_f, p − δ_f) independent,

  P(robust) = Σ_{c₀} P(c₀) Π_f P( c_f ≥ n_f (c₀/n₀ − 0.10) )

  P(non-robust) = Σ_{c₀} P(c₀) [ 1 − Π_f P( c_f > n_f (c₀/n₀ − 0.25) ) ]

evaluated with binomial survival functions and checked against brute-force enumeration (`robustlabel/labelmech.py`).
With no true drop (all δ_f = 0), the false non-robust rate peaks at 0.20 <!-- SIDDHANT_WORK/writeup/paper/numbers.tex: fs-lab -->
under our 16 / 10 × 2 recipe, 0.42 <!-- SIDDHANT_WORK/writeup/paper/numbers.tex: fs-dev --> under the dev recipe, and
0.28 <!-- SIDDHANT_WORK/writeup/paper/numbers.tex: fs-10x3 --> and 0.36 <!-- SIDDHANT_WORK/writeup/paper/numbers.tex: fs-10x5 -->
under 10 / 10 with 3 and 5 families. More families make it worse: each family is another chance to cross the
threshold.

![Label noise by recipe](figures/fig_label_noise.png)

The training set's recipe is unpublished, but it is not 10 / 10: its 20 distinct `max_drop` values cannot all be
written as a/10 − b/10. The smallest consistent (n₀, n_v) pairs include (8, 15), (16, 5) and (16, 10) <!-- SIDDHANT_WORK/writeup/paper/main.tex: text -->.

### 6.2 How much of the lab's fragility is real? The conditional null

**In plain words.** We want to test "no drop" without estimating p. Condition on the case's total number of correct
samples. If nothing drops, which slots those correct samples fall in is pure chance, and the chance is a known
counting problem.

**The maths.** Given T = c₀ + Σ_f c_f, the split (c₀, c₁, …, c_F) is multivariate hypergeometric under H₀. We
enumerate every split, giving each case's exact probability of a non-robust label under H₀ and an exact p-value for
its observed drop. Summed over the 78 lab cases, the null predicts
7.19 <!-- outputs/label_mechanics.json: lab > null > expected_spurious_if_no_true_drop --> non-robust labels; we
observed 9 <!-- outputs/label_mechanics.json: lab > null > observed_spurious --> (P(≥ 9) =
0.28 <!-- outputs/label_mechanics.json: lab > null > P_null_at_least_observed -->). Most lab non-robust labels are
consistent with chance, but not all: one Skywork case survives Bonferroni over all 78 cases (p
0.00022 <!-- outputs/baselines.json: lab > nonrobust_rows > 0 > null_pvalue --> against α
0.000641 <!-- outputs/baselines.json: lab > bonferroni_alpha_all_rows -->), two more are close
(0.00091 <!-- outputs/baselines.json: lab > nonrobust_rows > 1 > null_pvalue --> and
0.00134 <!-- outputs/baselines.json: lab > nonrobust_rows > 2 > null_pvalue -->). Dev has real signal:
56 <!-- outputs/label_mechanics.json: dev > null > observed_spurious --> non-robust labels against
35.1 <!-- outputs/label_mechanics.json: dev > null > expected_spurious_if_no_true_drop --> expected, though
63% <!-- outputs/label_mechanics.json: dev > null > share_of_spurious_explained_by_null | pct --> of them are within
chance.

### 6.3 Empirical Bayes: how reliable is each label?

**In plain words.** Instead of assuming how often cases are truly fragile, estimate the distribution of true drops from
all 78 cases at once, then ask, case by case, how likely the true drop is to be large.

**The maths.** A uniform prior on p (41 <!-- robustlabel/labelmech.py: text -->-point grid) and a per-family drop prior G on {−0.40, −0.35, …, 1.00} <!-- robustlabel/labelmech.py: text -->, shared by
families and independent across them given p. G is the nonparametric maximum-likelihood estimate (Kiefer and Wolfowitz
1956), fitted by EM for 300 <!-- robustlabel/labelmech.py: text --> iterations. On the lab, G puts 0.978 <!-- outputs/label_mechanics.json: lab > eb > G_mass_le_0.10 -->
on no drop and 0.022 <!-- outputs/label_mechanics.json: lab > eb > G_mass_ge_0.25 --> on a drop of 0.5. With two
families per case, that is π = 2 × 0.022 = 0.044 <!-- outputs/power.json: worlds > lab-fit > pi --> fragile cases,
about 3.4 <!-- outputs/baselines.json: lab > expected_truly_fragile_cases_lab_fit --> of the 78, and the three cases
the fit calls fragile (posterior ≥ 0.85 <!-- SIDDHANT_WORK/writeup/paper/main.tex: text -->) are exactly the three with the smallest null p-values above. A lab
non-robust label is truly non-robust with mean posterior 0.36 <!-- outputs/label_mechanics.json: lab > eb > observed_spurious_mean_p_true_spurious -->;
robust labels are 0.999 <!-- outputs/label_mechanics.json: lab > eb > observed_robust_mean_p_true_robust --> reliable.
These are posteriors for the 78 observed cases.

π rests on 78 cases. A problem bootstrap (200 <!-- outputs/pi_bootstrap.json: B --> resamples, G refit each time) gives π in
[0.000 <!-- outputs/pi_bootstrap.json: pi_quantiles > q025 -->, 0.090 <!-- outputs/pi_bootstrap.json: pi_quantiles > q975 -->]
(median 0.040 <!-- outputs/pi_bootstrap.json: pi_quantiles > q50 -->), and 5% <!-- outputs/pi_bootstrap.json: share_pi_zero | pct -->
of resamples put no mass on fragile drops at all.

### 6.4 The pre-registered test-retest

**In plain words.** If the label is mostly noise, labelling the same cases again with new random seeds should give
different labels. We wrote down how different before running it.

**The maths and the result.** `PREREG-G2.md`, written before any sample existed, predicted from the fitted model: 3-class
agreement 0.63 <!-- outputs/frontier.json: retest_lab-fit_mixed21 > agree_3class -->, Cohen's κ
0.21 <!-- outputs/frontier.json: retest_lab-fit_mixed21 > kappa_3class --> (90% predictive interval
[−0.08, 0.40] <!-- outputs/relabel_results.json: model_90pct_kappa -->), non-robust labels repeating
0.40 <!-- outputs/frontier.json: retest_lab-fit_mixed21 > spurious_repeats -->, robust repeating
0.77 <!-- outputs/frontier.json: retest_lab-fit_mixed21 > robust_repeats -->. We re-ran the lab recipe on the 7 mixed
problems × 3 models (756 <!-- outputs/relabel_results.json: n_samples --> samples,
$4.60 <!-- compute_ledger.jsonl: run_id=RUN-S-086 > actual_dollars -->). Observed: agreement 0.52 <!-- outputs/relabel_results.json: agree_3class -->,
κ 0.13 <!-- outputs/relabel_results.json: kappa --> (95% bootstrap [−0.29, 0.60] <!-- outputs/relabel_results.json: kappa_ci -->),
3 <!-- docs/data/derived_numbers.json: retest > nonrobust_repeated --> of 7 non-robust labels and 8 <!-- docs/data/derived_numbers.json: retest > robust_repeated --> of 11 <!-- docs/data/derived_numbers.json: retest > first_robust --> robust labels repeated, and only 4 <!-- docs/data/derived_numbers.json: retest > problems_still_mixed --> of 7 problems stayed mixed.

| first run ↓ / second run → | robust | non-robust | unlabelled |
|---|---|---|---|
| robust | 8 <!-- outputs/relabel_results.json: table_first_x_second > robust > robust --> | 1 <!-- outputs/relabel_results.json: table_first_x_second > spurious > robust --> | 2 <!-- outputs/relabel_results.json: table_first_x_second > unlabeled > robust --> |
| non-robust | 4 <!-- outputs/relabel_results.json: table_first_x_second > robust > spurious --> | 3 <!-- outputs/relabel_results.json: table_first_x_second > spurious > spurious --> | 0 |
| unlabelled | 3 <!-- outputs/relabel_results.json: table_first_x_second > robust > unlabeled --> | 0 | 0 |

(In `relabel_results.json` the outer key of `table_first_x_second` is the second run; a reviewer caught that our first
draft read it the wrong way round.) Base accuracy reproduces well (Pearson r 0.84 <!-- outputs/relabel_results.json: base_acc_test_retest_corr -->);
the thresholded difference reproduces poorly, though the κ interval does not exclude moderate agreement. As a
predictor of the original labels, the fresh label scores WPA 0.54 <!-- SIDDHANT_WORK/writeup/paper/main.tex: text -->,
about where the trace readers sit. This is label variation in Plank's (2022) sense, and here it is computable in
advance.

### 6.5 The Spearman attenuation bound

**In plain words.** If the label you score against is only partly the truth, even a perfect reader looks imperfect.

**The maths.** These figures come from simulating the lab-fit world (§6.6), so they differ slightly from the
posteriors for the observed cases in §6.3. In that world the observed label correlates with the true class at
φ = 0.457 <!-- outputs/power.json: worlds > lab-fit > recipes > lab 16/10+10 > reliability > phi_label_truth -->. A
robust label is right 0.992 <!-- outputs/power.json: worlds > lab-fit > recipes > lab 16/10+10 > reliability > P_truly_robust_given_robust_label -->
of the time, but a non-robust label is truly robust 0.716 <!-- outputs/power.json: worlds > lab-fit > recipes > lab 16/10+10 > reliability > P_truly_robust_given_nonrobust_label -->
of the time. Following Spearman's (1904) correction for attenuation, if a reader's errors are independent of the label noise,
its correlation with the observed label is at most its correlation with the truth times φ, so a reader that knows the
true class reaches an across-case AUROC against these labels of only about 0.638 <!-- outputs/power.json: worlds > lab-fit > recipes > lab 16/10+10 > reliability > auroc_ceiling_across_cases -->.
Readers whose scores track where the noise lands can exceed this (§4.6).

### 6.6 Power: how many mixed problems would be needed?

**In plain words.** Simulate many benchmarks from the fitted world, put a reader of known quality on each, score it
with exactly our test, and count how often it comes out significant.

**The design** (`analysis/power.py`). Each problem has 3 models. Each case draws an accuracy from the lab's empirical
accuracies and a true class: fragile with probability π (one random family drops by δ), else robust. Labels come from
the recipe. A reader scores s = d·1[truly robust] + N(0, 1), so its AUROC against the true class is Φ(d/√2); d = ∞ is
a perfect detector. Problems are generated until m are mixed in the observed labels, and the reader is scored by WPA
with the one-sided within-problem permutation test (with 500 <!-- analysis/power.py: text --> permutations per benchmark rather than 10,000); power is the share of 300 <!-- analysis/power.py: text --> benchmarks with p < 0.05.

| Lab-fit world, our recipe | 7 mixed | 20 mixed | 100 mixed |
|---|---|---|---|
| perfect detector | 0.16 <!-- outputs/power.json: worlds > lab-fit > recipes > lab 16/10+10 > readers > perfect detector > 0 > power_p05 --> | 0.44 <!-- outputs/power.json: worlds > lab-fit > recipes > lab 16/10+10 > readers > perfect detector > 1 > power_p05 --> | 0.94 <!-- outputs/power.json: worlds > lab-fit > recipes > lab 16/10+10 > readers > perfect detector > 3 > power_p05 --> |
| reader of true AUROC 0.75 | 0.07 <!-- outputs/power.json: worlds > lab-fit > recipes > lab 16/10+10 > readers > AUROC 0.75 > 0 > power_p05 --> | 0.13 <!-- outputs/power.json: worlds > lab-fit > recipes > lab 16/10+10 > readers > AUROC 0.75 > 1 > power_p05 --> | 0.41 <!-- outputs/power.json: worlds > lab-fit > recipes > lab 16/10+10 > readers > AUROC 0.75 > 3 > power_p05 --> |

![Power](figures/fig_power.png)

Two levers change this. **More samples:** with a 34 / 34 × 2 recipe, a perfect detector reaches power
1.00 <!-- outputs/power.json: worlds > lab-fit > recipes > calculator 34/34+34 > readers > perfect detector > 1 > power_p05 -->
at 20 mixed problems even in the lab-fit world. **More fragility:** if 25% <!-- outputs/power.json: worlds > fragile25 > pi | pct --> of cases drop by 0.30 <!-- outputs/power.json: worlds > fragile25 > delta --> ("fragile25"), our
recipe gives a perfect detector power 0.91 <!-- outputs/power.json: worlds > fragile25 > recipes > lab 16/10+10 > readers > perfect detector > 1 > power_p05 -->
at 20. Over the bootstrap range of π, perfect-detector power at 20 mixed problems runs from
0.05 <!-- SIDDHANT_WORK/writeup/paper/numbers.tex: pow-boot-q025-20 --> to
0.75 <!-- SIDDHANT_WORK/writeup/paper/numbers.tex: pow-boot-q975-20 -->. So our nulls are not evidence that readers
are blind, and they do not bound the effect: the upper ends of the WPA intervals in the forest plot are far above the perfect-detector expectation.

### 6.7 The recipe calculator

**In plain words.** Given a budget, which recipe keeps both kinds of label error small?

`robustlabel.labelmech.recipe_error(n0, nf, F)` returns the worst case over p in [0.2, 0.95] <!-- robustlabel/labelmech.py: text --> of the false non-robust
rate (no true drop) and the missed-fragile rate (one family drops 0.30 <!-- robustlabel/labelmech.py: text -->). `cheapest_recipe(target, F)` searches for the
smallest recipe meeting a target. Keeping both at ≤ 5% needs 34 / 34 with 2 families
(102 <!-- outputs/label_mechanics.json: calculator > cheapest > F2_target0.05 > samples --> samples per case; our lab
used 36), or 34 / 34 with 3 (136 <!-- outputs/label_mechanics.json: calculator > cheapest > F3_target0.05 > samples -->).

```python
from robustlabel import labelmech as lm
lm.recipe_error(n0=34, nf=34, F=2)
lm.cheapest_recipe(target=0.05, F=3)
lm.label_probs(p=0.6, deltas=[0, 0], n0=16, nf=[10, 10])
```

### 6.8 Within/between decomposition

Across lab and dev, 2 <!-- SIDDHANT_WORK/writeup/paper/numbers.tex: mundlak-nsig --> of
25 <!-- SIDDHANT_WORK/writeup/paper/numbers.tex: mundlak-n --> within-problem coefficients reach
nominal p < 0.05, about the 1.3 <!-- SIDDHANT_WORK/writeup/paper/numbers.tex: mundlak-exp --> expected by chance,
while the significant dev effects are between problems. For answer agreement on the 105 labelled dev cases, the
between-problem slope is 0.615 <!-- outputs/within_between.json: mundlak > dev > agree > xb > beta --> per SD and significant (p
0.024 <!-- outputs/within_between.json: mundlak > dev > agree > xb > p -->); the within-problem slope is larger,
0.796 <!-- outputs/within_between.json: mundlak > dev > agree > xw > beta -->, but less precise, with an interval
that crosses zero
([−0.05, 1.65] <!-- outputs/within_between.json: mundlak > dev > agree > xw > ci -->). That fits low power
better than a between-only effect.

---

## 7. Critical thinking: controls, disclosures, mistakes

### 7.1 Positive controls

A null result means little unless the reader can see *something*. Our control: can the reader tell correct from
incorrect samples, where gold correctness is known per sample? We report it three ways, from loosest to strictest:
pooled over all samples, within problem, and within case (same model, same problem). Only the within-case version rules
out difficulty and model accuracy. The judges pass (0.75 and 0.76 within case); the probe fails (0.53). We had first
reported the probe's within-problem value (0.63), the flattering one; the revision reports all three and drops the
probe from "competent readers". Lesson: pre-register the control's metric *and* its pass bar.

### 7.2 Disclosure of the dev-split selection

The paper first said every reader, sign and threshold was frozen before its output existed. That was wrong in two
places, and our own code and pre-registrations said so:

- the two questions in V (S1, S2), and V over V + agreement, were chosen by dev WPA among
  16 <!-- preregistrations/preregistration-judge-ship.md: text --> judge readouts, so their dev numbers are selected,
  not evidence; the S2 dev p 0.040 <!-- outputs/reader_table.csv: dataset=dev, reader=oss_S2 > wpa_p --> does not
  survive 16 looks;
- `small-v3-1` was chosen after `small-v3`'s validation score.

No threshold or normaliser was fit on dev, and the lab and Codabench evaluations are independent of these choices. The
dev problems come from sources the organisers list as validation/test leakage risks; we cannot check overlap.

### 7.3 Normaliser drift on validation

Model identity explains at most 4% <!-- SIDDHANT_WORK/writeup/paper/numbers.tex: eta-max-other --> of RA's variance on
train, lab and dev, but on the 14 validation cases η² = 0.60 <!-- outputs/baselines.json: drift > Codabench val > RA > eta2 -->.
With 4 models and 14 cases, chance alone gives η² about 0.23 <!-- outputs/baselines.json: drift > Codabench val > chance_eta2 -->,
so we added a permutation test (p 0.027 <!-- outputs/baselines.json: drift > Codabench val > RA > perm_p -->) and the
bias-adjusted ε² 0.48 <!-- outputs/baselines.json: drift > Codabench val > RA > epsilon2 -->. Validation problems were
harder for Qwen than our training problems, so RA's frozen normalisers called all five Qwen cases non-robust
(share called robust 0.0 <!-- outputs/drift.json: Codabench val > per_model > Qwen/Qwen3.5-4B > share_called_robust -->)
and all three DeepSeek cases robust (1.0 <!-- outputs/drift.json: Codabench val > per_model > deepseek-ai/DeepSeek-R1-0528-Qwen3-8B > share_called_robust -->).
Fourteen cases is weak evidence, but it is the failure the model-identity baseline predicts.

### 7.4 What the reviewers caught, and what we changed

Three reviewers read our code and recomputed our numbers; every factual criticism they raised proved correct.

| Finding | Fix |
|---|---|
| Dev-split selection not disclosed | §2.5 of the paper; selected values marked † |
| The probe counted as "competent" though it fails its control | full control reported; probe called weak evidence |
| A model-only feature does not score 0.5 on WPA | model-identity baseline and raw WPA added (§4.3) |
| Claims ("unidentifiable", "cannot be shown", "any leaderboard of similar size") outran a power analysis | claims rewritten as conditionals; table of conditions for power ≥ 0.8 |
| π is a point estimate from 78 cases | π bootstrap, dev-fit world, sensitivity grid over π and drop size |
| 80% of retest samples hit the 8k cap | truncation discussed in Limitations |
| η² = 0.60 on 14 cases has a high chance level | chance level, permutation p and ε² added |
| Test-retest table read the wrong way round; "best dev lead" misnamed; compute $25 vs $71 <!-- aimo-interp/reviews/30_revision_plan_and_responses.md: text -->; rounding drift between tables | fixed; every number generated from one file |
| The released archive did not run as documented | scripts read archive paths; tested from a fresh unzip |

### 7.5 What we would do differently

- **Count pairs before paying for anything.** Phase B scored 17 arms on 34 rows with 0 within-problem pairs, and lab-v1
  paid for 17 rows that were all robust. A two-line count would have said both runs could not answer the question.
- **Keep a forking-paths ledger.** One row per decision: what was chosen, among how many options, on which data.
  Generate the "deviations" paragraph from it.
- **Give each metric a list of trivial readers it must score 0.5 on** (problem-only, model-only, random) and report
  them as rows.
- **Write claims from the statistical object.** "With m problems and recipe r, power is x" instead of "cannot".
- **Bracket every assumption a headline depends on** before submission (π moved perfect-detector power at 20 problems
  from 0.05 to 0.75).
- **Size compute from tokens, not rows.** Estimates ran over (the test-retest was estimated at
  $3.50 <!-- compute_ledger.jsonl: run_id=RUN-S-086 > est_dollars --> and cost
  $4.60 <!-- compute_ledger.jsonl: run_id=RUN-S-086 > actual_dollars -->), and olympiad traces ran about
  1.4 <!-- getting-started/STEERING/06-LESSONS-LEARNED.md: text -->× longer than MATH traces.
- **Decide in advance how many validation looks we allow ourselves.**

---

## 8. Reproduction and compute

All analyses run on CPU from the archive root with Python 3.12, numpy, scipy, pandas, scikit-learn and matplotlib.

| Command | What it produces | Runtime |
|---|---|---|
| `python analysis/label_mechanics.py` | exact label noise, conditional null, empirical Bayes, oracle expectation, calculator | seconds |
| `python analysis/within_between.py` | positive controls, within/between regression | seconds |
| `python analysis/frontier.py` | counterfactual-check frontier, test-retest prediction | seconds |
| `python analysis/score_relabel.py` | the pre-registered test-retest | seconds |
| `python analysis/baselines.py` | model-identity baseline, drift permutation, oracle spread, truncation | about 3 min |
| `python analysis/power.py` | power of the within-problem test | about 25 min |
| `python analysis/power_sensitivity.py` | power over π, drop size, recipe, dev-fit world, π bootstrap | about 1 h on 8 cores |
| `python analysis/make_tables.py`, `make_figures.py` | the paper's tables and figures | seconds |
| `python docs/data/derive_numbers.py` | the few derived numbers this report adds | seconds |
| `python docs/figures/make_report_figures.py` | this report's figures | seconds |
| `python docs/check_numbers.py` | checks every sourced number in this report and the README | seconds |

`reader_table.py`, `probe.py`, `score_judge2.py` and `drift.py` need inputs we do not release (raw feature chunks,
residual states, the leaked dev texts, the Codabench log); their outputs are in `outputs/`.

**GPU inputs** (Modal, $7.58 <!-- docs/data/derived_numbers.json: ledger > report_gpu_runs --> in all):
`gpu/modal_judge2.py` (both judges, $1.60 <!-- compute_ledger.jsonl: run_id=RUN-S-079 > actual_dollars -->,
26 <!-- compute_ledger.jsonl: run_id=RUN-S-079 > actual_minutes --> min), `gpu/modal_states2.py` (residual states,
$1.38 <!-- compute_ledger.jsonl: run_id=RUN-S-080 > actual_dollars -->), `gpu/modal_relabel.py` (test-retest,
$4.60 <!-- compute_ledger.jsonl: run_id=RUN-S-086 > actual_dollars -->,
98 <!-- compute_ledger.jsonl: run_id=RUN-S-086 > actual_minutes --> A100 min).

**Compute ledger.** Every paid run is in `compute_ledger.jsonl`
(32 <!-- docs/data/derived_numbers.json: ledger > entries --> entries). The total is
$71.13 <!-- docs/data/derived_numbers.json: ledger > total --> of Modal credit:
$24.90 <!-- docs/data/derived_numbers.json: ledger > siddhant --> by Siddhant
(18 <!-- docs/data/derived_numbers.json: ledger > siddhant_entries --> runs: prefill, oracle sampling, lab-v1,
preflights, judges, states, test-retest) and $46.23 <!-- docs/data/derived_numbers.json: ledger > meghna --> by Meghna
(14 <!-- docs/data/derived_numbers.json: ledger > meghna_entries --> entries: clean-lab screening and labelling, SAE
runs, screens). The largest single entry was $16.74 <!-- compute_ledger.jsonl: run_id=RUN-M-018 > actual_dollars -->
(RUN-M-018).

---

## 9. Limitations and scope

- **Recipes.** Our noise and power figures describe train-style and lab recipes, not the organisers' unpublished,
  stricter test recipe.
- **Truncation.** The lab uses an 8k cap with a forced answer, not 100k: 80% <!-- outputs/relabel_results.json: truncated_share | pct -->
  of retest samples hit the cap (Qwen 99% <!-- outputs/baselines.json: truncation_retest > capped_share_by_model > Qwen/Qwen3.5-4B | pct -->,
  DeepSeek 99% <!-- outputs/baselines.json: truncation_retest > capped_share_by_model > deepseek-ai/DeepSeek-R1-0528-Qwen3-8B | pct -->,
  Skywork 41% <!-- outputs/baselines.json: truncation_retest > capped_share_by_model > Skywork/Skywork-OR1-Math-7B | pct -->),
  and forced answers were correct less often (0.71 <!-- outputs/baselines.json: truncation_retest > accuracy_capped_forced_answer -->
  against 0.96 <!-- outputs/baselines.json: truncation_retest > accuracy_finished -->). Lab labels partly measure
  robustness under truncation. At 100k, accuracies are likely nearer 0 or 1, where false non-robust labels are rarest,
  so our noise may overstate that of 100k labels, and our label-noise explanation may be weaker for them.
- **Model assumptions.** The power models, unlike the conditional null and the test-retest, assume independent family
  drops.
- **Small sets.** The lab has 7 mixed problems, mild variants and no Olmo; dev is leaked and selected the judge
  questions; the drift result rests on 14 cases.
- **White box.** The probe fails its positive control and the SAE study missed its bar, so white-box evidence is weak.
- **Beyond a single trace.** A counterfactual check that samples perturbed variants did better in simulation
  than our shipped readers did on the lab (0.53 <!-- SIDDHANT_WORK/writeup/paper/numbers.tex: bal-j1-lab --> and 0.51 <!-- SIDDHANT_WORK/writeup/paper/numbers.tex: bal-v31-lab --> balanced accuracy):
  balanced accuracy 0.64 <!-- outputs/frontier.json: lab-fit > 0 > bal_acc_vs_label --> with 2 samples per
  condition), but it is an upper bound: it assumes the label's perturbation families are known. We did not compare
  hidden states across original and perturbed runs.
- **The claim.** No reader we tested shows a within-problem robustness signal that survives correction, *at this
  recipe and scale*. That is a statement about detectability with these labels, not about whether robustness can be
  read from reasoning in general.

## References

Only works in the paper's bibliography are cited.

- Hewitt, J. and Liang, P. (2019). Designing and Interpreting Probes with Control Tasks. EMNLP.
- Kiefer, J. and Wolfowitz, J. (1956). Consistency of the Maximum Likelihood Estimator in the Presence of Infinitely
  Many Incidental Parameters. *Annals of Mathematical Statistics*.
- Mundlak, Y. (1978). On the Pooling of Time Series and Cross Section Data. *Econometrica*.
- Plank, B. (2022). The "Problem" of Human Label Variation: On Ground Truth in Data, Modeling and Evaluation. EMNLP.
- Spearman, C. (1904). The Proof and Measurement of Association between Two Things. *American Journal of Psychology*.
- Štefánik, M., Mondorf, P., Waldis, A., Spiegel, M., et al. (2026). AIMO Interpretability Challenge.
- byeolki (2026). Prompt Probes Read Solve Rate, Not Robustness: Negative Results from the AIMO Interpretability
  Challenge (Small Models Track). https://github.com/byeolki/aimo-interp
