# Competent Judges, Noisy Labels

**Why robustness is hard to detect in the reasoning traces of 4–8B models.**
Siddhant Chaudhary and Meghna Chaudhary · AIMO Interpretability Challenge, NeurIPS 2026, Small Models track.

- **Final leaderboard:** 5th of 40, score 78.7% (Small Models track). <!-- unsourced: final leaderboard as given by the authors; no file in this archive records it -->
- **Paper:** accepted to the AIMOInterp @ NeurIPS 2026 workshop ([OpenReview](https://openreview.net/forum?id=TaoSxY2kQZ),
  [PDF](report.pdf)).
- **Long version:** [`docs/extended-report.md`](docs/extended-report.md) covers the full path, every decision, worked
  examples and the statistics. Each of its numbers names the file it came from.

---

## The question

Take a small reasoning model (Qwen3.5-4B, Skywork-OR1-Math-7B, Olmo-3-7B-Think or DeepSeek-R1-0528-Qwen3-8B) and an
olympiad maths problem it can sometimes solve. Rename a variable, add an irrelevant sentence, or reword the question,
so the answer stays the same. Does the model still solve it?

The challenge asks you to predict that from the model's own reasoning on the *original* problem, without seeing the
variants. A (model, problem) pair is **robust** if its accuracy drops by at most 0.10 under every variant, and
**non-robust** if it drops by 0.25 or more.

## What actually happened in the competition: predicting hardness instead of robustness

On 15 September the organisers re-ran the best leaderboard entries on unseen problems and found that most of them fell
to or below chance, because they separated the labels using features of the *problems* rather than of the models.

We found one likely contributor in our own data. Under the training-style and lab recipes, a case at mid accuracy is
the one most likely to show a 0.25 drop by chance alone. So many non-robust labels track how hard a problem is for the
model rather than a real drop, and a reader that knows only difficulty (how long the trace runs, how often the model
says "wait", how unsure it is of its answer) can look strong across cases. Nothing guarantees that this carries over to
new problems.

An example from our development split: a judge that sees **only the problem text**, never the model's reasoning, and is asked "Would a
strong student usually solve this on a first attempt?" has the best across-case AUROC of all 32 <!-- docs/data/derived_numbers.json: dev_n_readers_tested --> readers we scored on
the development set: 0.72 <!-- docs/data/derived_numbers.json: dev_auroc_rank > 0 > auroc -->. It cannot know anything
about which model is robust. It knows which problems are hard.

So we spent the competition on two questions:

1. How do you score a reader so that knowing difficulty earns nothing?
2. Once you do, is there any robustness signal left in a single reasoning trace, and if not, why not?

## What we found

1. **The judges can read correctness.** Two LLM judges tell correct from incorrect samples *of the same model on the
   same problem* with AUROC 0.75 <!-- outputs/within_between.json: positive_control > qwen_Q1 > within_case -->
   (Qwen3.5-4B) and 0.76 <!-- outputs/within_between.json: positive_control > oss_Q1 > within_case --> (gpt-oss-120b).
2. **No reader we tested shows a within-problem robustness signal that survives correction.** Across 65 <!-- SIDDHANT_WORK/writeup/paper/numbers.tex: ntests -->
   reader tests (judges, trace statistics, counterfactual prefills, entropy indicators, a hidden-state probe), none
   survives Holm correction; the smallest corrected p is 0.10 <!-- SIDDHANT_WORK/writeup/paper/numbers.tex: minholm -->.
   The significant dev effects are between problems.
3. **Label noise is enough to explain this.** With no true drop at all, our labelling recipe calls a case non-robust up to
   20% <!-- SIDDHANT_WORK/writeup/paper/numbers.tex: fs-lab | pct --> of the time. We pre-registered a relabelling of
   the same cases with new seeds; it agreed with the first labels at Cohen's κ
   0.13 <!-- outputs/relabel_results.json: kappa --> (we had predicted 0.21 <!-- outputs/frontier.json: retest_lab-fit_mixed21 > kappa_3class -->).
4. **The test has little power at this size.** On our 7 problems with both labels, in a world fitted to our lab and
   with our recipe, even a *perfect* robustness detector would reach p < 0.05 only 16% <!-- outputs/power.json: worlds > lab-fit > recipes > lab 16/10+10 > readers > perfect detector > 0 > power_p05 | pct -->
   of the time. So our null results do not show that readers are blind; at this size the test has little power either way.

![Forest plot: no reader's within-problem score survives correction](docs/figures/fig_forest.png)

These conclusions are about readers of a single trace (plus prefill-only counterfactuals), these four models (three
in our clean lab), and the training-style and lab label recipes.
The organisers' test recipe is unpublished, and we make no claim about it.

---

## What we did

### 1. A metric that gives no credit for problem difficulty: within-problem pairwise accuracy (WPA)

> **Source paper: to be added.** We learned the within-problem pairwise idea from a published paper; its title and
> link go here before this repository is public.

The idea is to compare cases only *within the same problem*. On each problem that has at least one robust and one
non-robust case, take every (robust, non-robust) pair and ask whether the reader scores the robust one higher: 1 if
yes, 0.5 for a tie, 0 if no. Average over pairs within a problem, then over problems, each problem weighing the same.

Why it works: a feature of the problem alone gives every case on that problem the same score, so every pair is a tie
and unnormalised WPA is exactly 0.5, however well that feature tracks the labels across problems. Our problem-only judge confirms
it: its unnormalised WPA is 0.500 <!-- outputs/reader_table.csv: dataset=dev, reader=oss_Q3 > wpa_raw --> on dev and
0.500 <!-- outputs/reader_table.csv: dataset=lab, reader=oss_Q3 > wpa_raw --> on our lab.

What we built around it, because a metric alone is not a test:

- **Problem bootstrap** for intervals (pairs on one problem are not independent; the problem is the unit).
- **A within-problem permutation test**: shuffle labels only inside each problem, 10,000 times. We checked it on
  synthetic data first: a signal that exists only between problems got WPA 0.500 and p 1.0, while an ordinary
  row-level permutation test called the same signal significant (p 0.02 <!-- getting-started/AGENT_NOTES/SIDDHANT_AGENT/tried.md: text -->).
- **Holm correction** within each reader family, and a **within/between logistic regression** (Mundlak) with
  problem-clustered errors, which uses every labelled case, not only the problems with both labels.
- **A model-identity baseline.** A reviewer caught what we had missed: every within-problem pair compares two
  different models, so a feature of the *model* alone does not score 0.5. Scoring each case by its model's robust rate
  elsewhere reaches 0.675 <!-- outputs/baselines.json: model_identity > dev > wpa --> on dev. We now z-score every
  reader within model and report this baseline as a row.
- **A perfect-detector reference.** Because labels are noisy, a detector that knows the truth is expected to score only
  0.67 <!-- outputs/baselines.json: oracle_spread > lab > mean --> on the lab. That is an expectation, not a ceiling:
  our best lab readers scored 0.786 <!-- outputs/baselines.json: oracle_spread > lab > best_observed_reader_wpa -->,
  above that expectation but not significant after correction (Holm
  p 0.21 <!-- outputs/reader_table.csv: dataset=lab, reader=R3 > wpa_p_holm --> for the best of them).

### 2. Readers: what we tried, from text to activations

The judges and trace statistics see four samples per case, cut at 4,096 tokens, which is what a submission can afford on the evaluation
GPU.

- **LLM judges.** We wrote ten yes/no questions about reasoning habits (does the solver use a general method rather
  than small cases, does it check a result, does it guess a pattern, does it misread the problem) and asked them of
  Qwen3.5-4B and gpt-oss-120b. Rather than sampling an answer, we read the judge's next-token probabilities and take
  P(yes) = p(Yes) / (p(Yes) + p(No)). That gives a continuous score that can rank cases, costs one forward pass per
  question, and is deterministic, so the score in our offline runs and inside the submission match. We force the next
  token to be the answer (an empty think block for Qwen, the "final" channel for gpt-oss) and, offline, put the
  question after the shared trace so vLLM's prefix cache reuses the trace across questions.
- **Trace statistics.** Hesitation rate ("wait" per 1,000 tokens), the lowest token probability inside the final
  answer, agreement among the four final answers, mean log-probability of the last 512 reasoning tokens, and whether
  the model finished inside the cap. In our data their significant effects were between problems, which is what a
  measure of difficulty would show.
- **Counterfactual prefills.** The label is a *change* under perturbation, so we measured one without sampling:
  teacher-force the gold answer after the original and after edited prompts, and compare its log-probability and the
  next-token KL divergence. Tied for the highest lab WPA of anything we tried
  (0.79 <!-- outputs/reader_table.csv: dataset=lab, reader=R3 > wpa -->), not significant after correction. A prefill measures belief in a known answer; the label is about whether sampling
  finds it.
- **Entropy and commitment indicators** (Meghna, pre-registered): entropy level and slope, self-correction rate,
  agreement across 16 answers, premature commitment. None survived.
- **A hidden-state probe** on the residual stream, trained on per-sample correctness. It failed its own positive
  control (0.53 <!-- outputs/within_between.json: positive_control > probe > within_case --> within case), so its
  null says little; we report it as weak evidence.
- **Sparse autoencoders** (Meghna): Qwen3.5-4B with JumpReLU SAEs. Layer 15 missed our pre-registered
  reconstruction bar (explained variance 0.584 <!-- SIDDHANT_WORK/writeup/paper/main.tex: text --> against 0.6 <!-- SIDDHANT_WORK/writeup/paper/main.tex: text -->), so we
  read layer 27 <!-- SIDDHANT_WORK/writeup/paper/main.tex: text -->. We catalogued eleven features, seven of them interpretable concepts (for example "locking a number
  and starting the write-up"). Four were tested on the five problems where the model both succeeded and failed; none
  passed.

![The judges read correctness; no reader shows a within-problem robustness signal](docs/figures/fig_positive_control.png)

### 3. The data analysis: how noisy is the label?

Most of the paper's weight sits here, because "nothing worked" is only useful if you can say why.

- **An exact label model.** Each case's counts are binomial, so the probability of every label can be computed exactly
  for any accuracy and recipe. With no true drop, the false non-robust rate peaks at mid accuracy:
  0.20 <!-- SIDDHANT_WORK/writeup/paper/numbers.tex: fs-lab --> for our 16 / 10 × 2 recipe and
  0.42 <!-- SIDDHANT_WORK/writeup/paper/numbers.tex: fs-dev --> for the development split's 8 / 6 × 3. More
  perturbation families make it *worse*: each one is another chance to cross the line.
- **A conditional null.** If nothing changes under perturbation, where a case's correct samples land among the
  conditions is a known counting problem (hypergeometric), so we can test each case without estimating its accuracy.
  Over our 78 <!-- outputs/label_mechanics.json: lab > n --> lab cases, chance alone predicts 7.2 <!-- outputs/label_mechanics.json: lab > null > expected_spurious_if_no_true_drop -->
  non-robust labels; we saw 9 <!-- outputs/label_mechanics.json: lab > null > observed_spurious -->.
- **Empirical Bayes.** We estimated the distribution of true drops from all 78 cases at once (Kiefer–Wolfowitz
  nonparametric maximum likelihood, fitted by EM). It says a lab non-robust label is truly non-robust with mean
  probability 0.36 <!-- outputs/label_mechanics.json: lab > eb > observed_spurious_mean_p_true_spurious -->, and it picks
  out the same three cases the conditional null flags.
- **A pre-registered test-retest.** We wrote down the expected agreement before relabelling 21 <!-- outputs/relabel_results.json: n_rows --> cases with new seeds
  (756 <!-- outputs/relabel_results.json: n_samples --> samples). Base accuracy reproduced (r
  0.84 <!-- outputs/relabel_results.json: base_acc_test_retest_corr -->); the label reproduced poorly (κ 0.13, 95% interval
  −0.29 to 0.60 <!-- outputs/relabel_results.json: kappa_ci -->, which does not exclude moderate agreement).
- **Power analysis.** We simulated benchmarks from the fitted model and asked how often each reader would come out
  significant. In the lab-fit world with our recipe, a perfect detector needs about 100 problems with both labels for
  power
  0.94 <!-- outputs/power.json: worlds > lab-fit > recipes > lab 16/10+10 > readers > perfect detector > 3 > power_p05 -->,
  or a better recipe: with 34 samples per condition it reaches
  1.00 <!-- outputs/power.json: worlds > lab-fit > recipes > calculator 34/34+34 > readers > perfect detector > 1 > power_p05 -->
  at 20.
- **A recipe calculator** (`robustlabel/labelmech.py`) that, given a target error rate, returns the cheapest labelling
  recipe. Keeping both label errors at or below 5% needs 34 / 34 with two families,
  102 <!-- outputs/label_mechanics.json: calculator > cheapest > F2_target0.05 > samples --> samples per case.

![Same base accuracy, three different labels](docs/figures/fig_label_example.png)

### 4. A clean label lab

The training set has 0 <!-- SIDDHANT_WORK/writeup/paper/main.tex: text --> problems with both labels, so it cannot test any within-problem idea. Our first self-labelled
lab (easy competition problems) was all robust: every model solved everything. Meghna rebuilt it on 26 <!-- SIDDHANT_WORK/writeup/paper/main.tex: text --> problems from
2025–26 olympiads (SMT, BRUMO, CMIMC, HMMT) outside the organisers' leak list, screened for mid-range solve rates, with
a hand-written in-story distractor and a question-first rephrase per problem, each checked to keep the answer. Labels
use 16 original and 10 per-variant samples per case. It is released in [`clean_lab/`](clean_lab/) with a dataset card.

### 5. Systems: shipping readers that run offline under a time limit

A submission is a zipped bundle that runs offline on the evaluation GPU (an RTX PRO 6000) with a one-hour limit, and
writes its predictions only after the last model is processed. Lose the clock and you lose every prediction.

- **A global time budget.** Each call gets a share of one 2,700 <!-- bundles/small-v3-1/aimo_v3_budget.py: text -->-second
  budget (900 s headroom), weighted by model cost, and a generation batch starts only if it is expected to finish.
  Generation that hits the deadline stops cleanly and falls back to a forced answer.
- **Out-of-memory back-off.** Batches halve and retry on a CUDA out-of-memory error.
- **Measured throughput.** `small-v2` generated at 629 <!-- SIDDHANT_WORK/SUBMISSION_LOGS/submissions.jsonl: text -->
  to 235 <!-- SIDDHANT_WORK/SUBMISSION_LOGS/submissions.jsonl: text --> tokens/s across the four models, about
  51 <!-- SIDDHANT_WORK/SUBMISSION_LOGS/submissions.jsonl: text --> s per case. The 120B judge in `small-j1` used
  11–14 s per case and peaked at 69 <!-- SIDDHANT_WORK/SUBMISSION_LOGS/submissions.jsonl: text --> GiB.
- **Offline equals online.** The bundle rebuilds the offline judge prompts token for token (it even pins the chat
  template's date line), so a threshold fitted offline means the same thing at evaluation time. `small-v3-1`, a
  rewrite of `small-v2`'s runtime with the same rule, reproduced its 14 validation predictions case by case.
- **Reproducible GPU runs.** Offline sampling and judging ran on Modal with vLLM, as detached jobs whose inputs are
  pinned by sha256; every step refuses to run on a hash mismatch. Every paid run is in
  [`compute_ledger.jsonl`](compute_ledger.jsonl): $71.13 <!-- docs/data/derived_numbers.json: ledger > total --> in
  total.

### 6. Process: how we tried to keep ourselves honest

- **Pre-registration.** Every reader, sign and threshold was written down, with its decision rule, before its GPU
  output existed; the files and their hashes are in [`preregistrations/`](preregistrations/). The test-retest
  prediction was a number, written before any sample.
- **Disclosed exceptions.** Two choices were not frozen in advance and are disclosed in the paper: the two judge
  questions in the shipped rule were picked on the development split among 16 <!-- preregistrations/preregistration-judge-ship.md: text -->
  readouts, and `small-v3-1` was chosen after `small-v3`'s validation score.
- **Positive controls.** A reader that fails to see correctness tells you nothing when it fails to see robustness. We
  report correctness AUROC pooled, within problem and within case; only the last rules out difficulty.
- **Review.** Three reviewers read our code and recomputed numbers. They caught the model-identity gap, overstated
  claims ("cannot be shown" became statements about power at a given size), and a table read the wrong way round. All
  are fixed and listed in the extended report.

---

## The competition, upload by upload

| Date | Submission | Codabench ID | What it does | Small val |
|---|---|---|---|---|
| 10-11 | `small-v1` | — | constant True (our pre-registered fallback when nothing passed) | 7 <!-- docs/data/codabench_submissions.csv: name=small-v1 > correct -->/14 |
| 10-11 | `small-v2` | 976766 | RA: hesitation rate + answer confidence | 9 <!-- docs/data/codabench_submissions.csv: codabench_id=976766 > correct -->/14 |
| 10-12 | `small-v3` | — | RA + a familiarity score that carried a per-model offset | 7 <!-- docs/data/codabench_submissions.csv: name=small-v3 > correct -->/14 |
| 10-12 | **`small-v3-1`** | 980127 | RA with a global time budget (**submitted**) | 9 <!-- docs/data/codabench_submissions.csv: name=small-v3-1 > correct -->/14 |
| 10-12 | `small-always-false` | 980217 | constant False | 7 <!-- docs/data/codabench_submissions.csv: name=small-always-false > correct -->/14 |
| 10-15 | **`small-j1`** | 987913 | gpt-oss-120b judge, rule V (**submitted**) | 8 <!-- docs/data/codabench_submissions.csv: name=small-j1 > correct -->/14 |
| 10-15 | `small-vj5` | 989130 | equal-weight ensemble of RA, V and answer agreement | 7 <!-- docs/data/codabench_submissions.csv: name=small-vj5 > correct -->/14 |

`small-v2` was also re-uploaded (980079, 9/14), and a 19 <!-- docs/data/codabench_submissions.csv: name=always-true > n_cases -->-case always-True entry was uploaded before the validation set
was rebuilt. Full list: [`docs/data/codabench_submissions.csv`](docs/data/codabench_submissions.csv).

The validation set has 14 cases, so 9 of 14 against a constant's 7 is not distinguishable from chance (one-sided
binomial p 0.21 <!-- SIDDHANT_WORK/SUBMISSION_LOGS/submissions.jsonl: text -->). We treated it as a check that the
bundle ran, not as evidence.

![Every upload sits within two cases of a constant](docs/figures/fig_timeline.png)

---

## Repository layout

| Path | What |
|---|---|
| `report.pdf` | the paper (revised, accepted version) |
| `docs/extended-report.md` | the long technical report, with figures in `docs/figures/` |
| `docs/check_numbers.py` | checks every sourced number in the extended report and this README against its file |
| `robustlabel/labelmech.py` | exact label model: label probabilities, conditional null, empirical Bayes, split-half, recipe calculator |
| `analysis/` | every CPU analysis behind the report |
| `gpu/` | the three Modal jobs (judges, hidden states, test-retest) and the judge question set |
| `judge/judge_v1.py` | frozen judge questions and P(yes) scoring |
| `bundles/` | the two submitted bundles; each runs offline using only cached checkpoints and the files in its zip |
| `training/` | the scripts and fitted constants that built the bundles |
| `outputs/` | all result files used in the report, including both judges' raw answers (RUN-S-079) |
| `clean_lab/` | the clean label lab; see `clean_lab/DATASET_CARD.md` |
| `dev_split/` | ids, per-condition counts, labels and reader scores for the leaked development split. Problem texts are omitted under the competition leak rule. |
| `preregistrations/` | the pre-registrations, each written before its run |
| `compute_ledger.jsonl` | every paid GPU run: GPU, minutes, dollars |

## What runs from the archive (CPU)
Python 3.12 with numpy, scipy, pandas, scikit-learn and matplotlib. From the archive root:
```
python analysis/label_mechanics.py     # exact label noise, conditional null, empirical Bayes, ceiling, calculator
python analysis/within_between.py      # positive controls (pooled / within problem / within case); within/between regression
python analysis/frontier.py            # counterfactual-check frontier and the test-retest prediction
python analysis/score_relabel.py       # pre-registered test-retest (reads clean_lab/test_retest_samples)
python analysis/baselines.py           # model-identity baseline, drift permutation test, oracle spread, truncation (~3 min)
python analysis/power.py               # power of the within-problem test (about 25 min)
python analysis/power_sensitivity.py   # power over fragility, drop size, recipe, dev-fit world, pi bootstrap (~1 h, 8 cores)
python analysis/make_tables.py         # tables and the numbers used in the text -> tables/
python analysis/make_figures.py        # figures -> figures/
python docs/data/derive_numbers.py     # the few extra numbers the extended report quotes
python docs/figures/make_report_figures.py   # the extended report's figures
python docs/check_numbers.py           # check every sourced number in docs/extended-report.md and README.md
```
`analysis/paths.py` resolves inputs in both this archive and our working repository. `power_sensitivity.py --quick`
is a 2-minute smoke test.

These four need inputs we do not release, and stop with a message naming the missing input; their outputs are in
`outputs/`:
- `reader_table.py` (raw per-sample feature chunks and the lab's feature tables),
- `probe.py` (residual states; regenerate with `gpu/modal_states2.py`),
- `score_judge2.py` (clean-lab traces and raw judge prompts; regenerate with `gpu/modal_judge2.py`),
- `drift.py` (the Codabench ingestion log of `small-v3-1`).

Dev-split problem texts are not released (competition leak rule); `dev_split/` has ids, per-condition correct
counts, labels and reader scores.

## Regenerate GPU inputs (Modal, about $7.6)
```
modal run --detach gpu/modal_judge2.py --run-id RUN-S-079    # Qwen3.5-4B (A100) + gpt-oss-120b (H100), $1.60
modal run --detach gpu/modal_states2.py --run-id RUN-S-080   # residual states, L4, $1.38
modal run --detach gpu/modal_relabel.py --run-id RUN-S-086   # test-retest, 3 x A100, $4.60
```
These read the stored K4 × 4,096 traces in `clean_lab/traces_k4_4096` (copied to the `aimo-features` volume) and the
checkpoints in the `aimo-hf-cache` volume.

## Reproduce the two shipped submissions
Training data is `aimo-interp/train-main-v2` only (the 37 Small-track rows; 34 labelled). `training/` mirrors our
working folder, so run its scripts from a checkout where `training/` is `SIDDHANT_WORK/`, inside a clone of
`aimo-interp/getting-started` (for `components/`). Each step pins the sha256 of its inputs and refuses to run on a mismatch.

`small-v3-1` (980127): RA = mean(Φ(−z_wait), Φ(z_ansminp)) at K 4 × 4,096 tokens; robust iff RA ≥ 0.3886.
```
modal run --detach training/tools/modal_oracle.py --run-id RUN-S-012   # train traces (vLLM, A100), cut at 4,096
python training/tools/build_train_e1_features.py   # -> features/train_e1.csv + per-model normalisers (label-free)
python training/tools/train_e1_eval.py             # -> experiments/PREREG-SUB2/constants.json (tau by LOFO on train)
python training/tools/build_bundle_v3.py --variant small-v3-1
```
`small-j1` (987913): gpt-oss-120b judge, V = mean(P(yes) on questions S1, S2) over the 4 samples; robust iff V ≥ 0.1198.
```
modal run --detach training/tools/modal_judge.py --run-id RUN-S-072    # judge answers on the train traces (H100)
python training/tools/eval_judge.py --run-id RUN-S-072                 # -> experiments/RUN-S-072/case_scores.csv
python training/tools/fit_judge_ship.py            # -> experiments/J1-FINAL/constants.json (tau fit on train only)
python training/tools/build_bundle_j1.py
```
The fitted constants are committed in `training/experiments/`, so `build_bundle_*.py` can be run directly, and
`fit_judge_ship.py` runs from the shipped `RUN-S-072/case_scores.csv`. `eval_judge.py` also scores the leaked
development split, whose texts we may not publish, so its inputs are not in this release; its output is. The two
questions, and V over V + agreement, were chosen by dev WPA among 16 readouts (comparison only; disclosed in
Section 2.5 of the paper, `report.pdf`); no number in either bundle was fit on it. `small-v3-1` was chosen after `small-v3`'s
validation score. Zip a bundle folder
with `small.txt` at the root and upload it to the Small track.

## Recipe calculator
```python
from robustlabel import labelmech as lm
lm.recipe_error(n0=34, nf=34, F=2)     # worst-case false-non-robust and missed-fragile rates over p in [0.2, 0.95]
lm.cheapest_recipe(target=0.05, F=3)  # smallest recipe with both error rates <= 5%
lm.label_probs(p=0.6, deltas=[0, 0], n0=16, nf=[10, 10])  # exact label distribution for one case
```

## Citation
```bibtex
@inproceedings{chaudhary2026competent,
  title     = {Competent Judges, Noisy Labels: Why Robustness Is Hard to Detect in the Reasoning Traces of 4--8B Models},
  author    = {Chaudhary, Siddhant and Chaudhary, Meghna},
  booktitle = {AIMOInterp Workshop at NeurIPS 2026},
  year      = {2026},
  url       = {https://openreview.net/forum?id=TaoSxY2kQZ}
}
```

## Licences
- Code: MIT.
- Clean-lab problem texts and derived files: CC BY-NC-SA 4.0 (MathArena).
- Dev-split labels: from byeolki/aimo-interp (MIT).
