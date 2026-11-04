# Pre-registration: small-v4 = RA with T5 premature commitment (REC-S-061)

**Agent: Siddhant's agent** · written 2026-10-12 before any T5 value was computed on our data and before the
held-out confirmation run (RUN-S-063) returned. Frozen copy: `SIDDHANT_WORK/experiments/PREREG-V4/`.

## 1. Why
- RA (small-v2 / small-v3-1, 9/14 on val) has two members. Wait has no clean support: Meghna's clean lab
  T3 z-AUROC is 0.519. Its per-model normalizers drift 1–3 SD on new problems (RUN-S-062).
- T5 premature commitment is the only trace scalar with clean, non-leaked support: on Meghna's 26 clean
  problems × 3 models, z-AUROC 0.753 [0.65, 0.86] and raw 0.662. It is between-problem: within-problem
  z-WPA is 0.643 [0.36, 0.93] on 7 problems, and it failed her survival call.
- Known bias: T5 was chosen *because* of that score. The held-out run (§5) therefore tests whether our
  cheap version (K4, first 4,096 tokens, forced answer at 4,096) keeps the signal on the same labels. It is
  not independent evidence. Independent evidence is the sign on train-main-v2 (§4).

## 2. Features (E1 = K4 × cap 4,096, vLLM for train / held-out, the HF Gumbel sampler in the bundle)
- `wait`, `ansminp`: features_v2 (unchanged).
- `t5`: `v4/features_v4.t5_rate` on each sample's first 4,096 generated ids, mean over K. Same code on
  train (oracle_v1 k0–3), the held-out set and in the bundle.

## 3. Arms (order RT, RAT; reference RA; report-only T5)
- RT = ½(Φ(z ansminp) + Φ(−z t5)).
- RAT = ⅓(Φ(−z wait) + Φ(z ansminp) + Φ(−z t5)).
- Sign: more early claims → less robust, as in Meghna's A1.
- Normalizers: the prereg-sub2 §3.4 rule (per-model mean; own population SD if ≥ 8 rows, else pooled
  within-model SD) on the 37 train rows, recomputed without the held-out family inside LOFO folds.
- RA keeps its frozen Sub2 constants.

## 4. Train side (34 labelled rows, LOFO by family)
- τ by prereg-sub2 §4 (`prereg_eval.choose_tau` / `tau_full`).
- Reported: pb-acc, cb-pb-acc, AUROC, perm p (2,000), Holm over the 2 arms, problem-mean control.
- Eligible iff cb-pb-acc > 0.50 and AUROC > 0.50.
- Report-only: train AUROC of T5 alone. If it is < 0.50, T5's train sign contradicts the clean lab, which
  is noted in the decision.

## 5. Held-out confirmation (used once)
- Data: Meghna's `labels.csv`, the 57 labelled rows on 25 problems (Qwen, Skywork, DeepSeek), with E1
  features from RUN-S-063.
- Nothing is fit here: τ and normalizers are frozen from §4.
- Reported per arm (RA, RT, RAT, T5):
  - AUROC,
  - class-balanced accuracy at τ,
  - plain accuracy,
  - predicted-True share per model (offset check),
  - WPA on the mixed problems (descriptive; 7 problems).

## 6. Decision
Walk RT, then RAT. Ship the first arm that meets all three conditions:
- (a) eligible on train (§4);
- (b) held-out AUROC ≥ RA's held-out AUROC;
- (c) held-out class-balanced accuracy ≥ RA's held-out class-balanced accuracy.

If neither qualifies, ship nothing new: small-v3-1 stays the RA nominee.
Bundle `small-v4` = small-v3-1 (sampler, global budget, fallbacks) + `aimo_v4_features` + T5 computed from
the generated ids. Label: "HEDGE: between-problem evidence; T5 chosen from Meghna's clean lab".

## 7. Degrees of freedom
2 shipping arms, 0 tuned weights, 1 τ each, and 1 decision rule. Disclosed in the report: T5 was selected
after seeing its clean-lab score, and the held-out set is the same 26 problems.

## Amendments
(none)

### Amendment A1 — 2026-10-13, AFTER the train and held-out results (post hoc, disclosed)

- Result of §6: the rule selected RT (train cb 0.646 / AUROC 0.604; held-out AUROC 0.632 vs RA 0.627, cb 0.590 vs
  0.510).
- Override: RT is not shipped. The standing lesson of 2026-10-12 (`STEERING/06-LESSONS-LEARNED.md`, always loaded,
  older than this file) rejects any cross-model member whose per-model mean is off by more than about 0.3 SD.
  - At the 4,096-token window, t5 = 0 for 69–96% of cases, so Φ(−z t5) collapses to a per-model constant
    (Qwen 0.61, Skywork 0.50, Olmo 0.80, DeepSeek 0.68 at t5 = 0), with within-model SD 0.07–0.18 on the
    held-out set.
  - T5 alone has train AUROC 0.394 and held-out AUROC 0.475, so the RT gain is an offset, not a T5 signal.
  - Meghna's clean-lab T5 signal (8k, 16 samples) does not survive the bundle's K4 × 4k budget.
  - §6 should have included this check as a gate. That omission is logged as a lesson.
- New ship (Meghna's submission path, step 2: "after confirmation, refit on train-main-v2 plus the clean lab"):
  small-v4 = the RA rule unchanged (small-v3-1 code), with:
  - the §3.4 normalizers refit label-free on the 37 train rows plus the 78 held-out E1 rows (Olmo: train
    only), and
  - τ refit by the prereg-sub2 §4 rule on the 34 + 57 labelled rows, LOFO grouped by family / problem.
- RA's held-out confirmation, which this rests on: AUROC 0.627 [0.46, 0.77], WPA 0.714 on 7 mixed problems.
- After this, no clean confirmation set remains. Script: `tools/eval_v4b.py`.
