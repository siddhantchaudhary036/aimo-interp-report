# Clean label lab: robustness labels for small reasoning models

Built by Meghna, with traces and analysis by Siddhant. Released with the report *Competent Readers,
Unidentifiable Target* (AIMO Interpretability Challenge, NeurIPS 2026).

## What it is
- **Cases:** 78 (problem, model) cases: 26 olympiad problems × Qwen3.5-4B, Skywork-OR1-Math-7B and
  DeepSeek-R1-0528-Qwen3-8B. Olmo-3-7B-Think is not included.
- **Labels:** robustness at an 8,192-token forced-answer budget. This is **not** the organizers' 100k-token label.
- **Label counts:** 48 robust, 9 non-robust and 21 unlabeled. Seven problems are mixed, meaning they have at least one
  robust and one non-robust case.
- **Test-retest:** the 7 mixed problems were relabeled with fresh seeds (756 samples).

## Files
| File | Contents |
|---|---|
| `problems.jsonl` | `cc_id` (= `problem_id`), `source`, `gold`, `problem` text |
| `frozen_problems.csv` | the 26 ids, source and origin (screen or byeolki pool) |
| `variants.jsonl` | the hand-written `distractor_sentence` and `rephrase` per problem, plus `answer_note`, a re-derivation showing the gold answer is unchanged |
| `labels.csv` | `base_acc` (16 originals), `acc_distractor` and `acc_rephrase` (10 each), `max_drop`, `label` |
| `label_counts_and_posteriors.csv` | integer correct counts, the exact chance-null probability and p-value, and the empirical-Bayes posterior P(truly robust / truly non-robust) |
| `test_retest.json`, `test_retest_samples/` | the fresh-seed relabel of the 7 mixed problems: per-sample correctness, agreement and κ |
| `traces_k4_4096/<model>/chunk_00.jsonl.gz` | 4 reasoning traces per case (token ids, log-probs, forced answer, gold correctness) at a 4,096-token cap, as used by the readers in the report |

## How labels were made
- **Original problem:** 16 samples, temperature 1.0, top-k 40, top-p 0.95, cap 8,192. A capped sample is closed with
  a greedy forced answer.
- **Variants:** 10 samples each on the distractor and on the rephrase.
- **Rule:** robust if max over families of (base accuracy − variant accuracy) ≤ 0.10; non-robust if ≥ 0.25; otherwise
  unlabeled.
- **Variants are hand-written and mild:**
  - the distractor is one in-story sentence whose integers are disjoint from the problem and the answer;
  - the rephrase moves the question first and keeps the same integers.

## Known limits (measured in the report)
- **Labels are noisy.**
  - Chance alone predicts 7.2 of the 9 non-robust labels.
  - A non-robust label is truly non-robust with posterior probability 0.36.
  - A fresh-seed relabel gives κ = 0.13, and 3 of 7 non-robust labels repeat.
  - Robust labels are reliable: posterior probability 0.99 or higher.
- **Cap:** truncation is 0.99 for Qwen and DeepSeek and 0.56 for Skywork, so most samples end in a forced answer.
- **Leakage checks:** an exact-match check against `train-main-v2` was run. No near-duplicate embedding check has been
  run.

## Provenance and licence
- **Problem texts:** from SMT 2025, BRUMO 2025, CMIMC 2025 and HMMT February 2025/2026, taken from the MathArena
  datasets on Hugging Face (CC BY-NC-SA 4.0) and byeolki/aimo-interp (MIT).
- **Excluded:** AIME 2024–2026, the AIMO public reference problems, JMO, `problems-public`, and exact copies of
  `train-main-v2`.
- **Release licence:** CC BY-NC-SA 4.0 for problem texts and everything derived from them. This means non-commercial
  use, with attribution, under the same terms.

## Intended use
Evaluating whether a method can predict robustness within a problem. Report power: with 7 mixed problems, even a
perfect detector reaches p < 0.05 only 16% of the time (report §4).
