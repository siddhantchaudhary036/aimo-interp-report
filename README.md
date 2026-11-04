# Competent Readers, Unidentifiable Target

Code and data for the technical report on the AIMO Interpretability Challenge, Small Models track
(NeurIPS 2026). Authors: Siddhant Chaudhary and Meghna Chaudhary.

| Codabench submission | ID | Method | Small val |
|---|---|---|---|
| `small-v3-1` | 980127 | RA (hesitation + answer confidence, frozen per-model normalisers) | 9/14 |
| `small-j1` | 987913 | gpt-oss-120b verification judge (rule V) | 8/14 |

The bundles are in `bundles/`. Each runs offline on the evaluation image and uses only the cached checkpoints and the
files in its zip.

## Layout
| Path | What |
|---|---|
| `report.pdf` | the report |
| `robustlabel/labelmech.py` | exact label model: label probabilities, conditional null, empirical Bayes, split-half, recipe calculator |
| `analysis/` | every CPU analysis behind the report |
| `gpu/` | the three Modal jobs (judges, hidden states, test-retest) and the judge question set |
| `judge/judge_v1.py` | frozen judge questions and P(yes) scoring |
| `outputs/` | all result files used in the report, including both judges' raw answers (RUN-S-079) |
| `clean_lab/` | the clean label lab; see `clean_lab/DATASET_CARD.md` |
| `dev_split/` | ids, labels and reader scores for the leaked development split. Problem texts are omitted under the competition leak rule. |
| `preregistrations/` | the pre-registrations, each written before its run |
| `compute_ledger.jsonl` | every paid GPU run: GPU, minutes, dollars |

## Reproduce (CPU, about 30 minutes)
Python 3.12 with numpy, scipy, pandas, scikit-learn and matplotlib. Run in this order:
```
python analysis/label_mechanics.py   # exact label noise, null, empirical Bayes, ceiling, calculator
python analysis/reader_table.py      # every reader x dataset: AUROC, within-problem accuracy, permutation, Holm
python analysis/score_judge2.py      # judge positive controls and the frozen small-j1 rule on the clean lab
python analysis/probe.py             # target-state probes (needs the regenerated states, see below)
python analysis/within_between.py    # within-problem positive control; within/between logistic decomposition
python analysis/power.py             # identifiability: power of the within-problem test (about 25 min)
python analysis/drift.py             # normaliser drift across problem sets
python analysis/frontier.py          # counterfactual-check frontier and test-retest prediction
python analysis/score_relabel.py     # pre-registered test-retest
python analysis/make_figures.py; python analysis/make_tables.py
```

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
questions were chosen on that split (comparison only); no number in either bundle was fit on it. Zip a bundle folder
with `small.txt` at the root and upload it to the Small track.

## Recipe calculator
```python
from robustlabel import labelmech as lm
lm.recipe_error(n0=34, nf=34, F=2)     # worst-case false-non-robust and missed-fragile rates over p in [0.2, 0.95]
lm.cheapest_recipe(target=0.05, F=3)  # smallest recipe with both error rates <= 5%
lm.label_probs(p=0.6, deltas=[0, 0], n0=16, nf=[10, 10])  # exact label distribution for one case
```

## Licences
- Code: MIT.
- Clean-lab problem texts and derived files: CC BY-NC-SA 4.0 (MathArena).
- Dev-split labels: from byeolki/aimo-interp (MIT).
