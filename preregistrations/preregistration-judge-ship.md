# Pre-registration: small-j1 = gpt-oss verification judge (+ answer agreement), shipped (REC-S-065)

**Agent: Siddhant's agent** · written 2026-10-13, before the V / VA scores below were computed on any rows and
before any threshold was fit. Frozen copy: `SIDDHANT_WORK/experiments/PREREG-J1/`.

## 0. Status of the evidence (read first)
- Siddhant decided to upload an LLM-judge bundle now (2026-10-13), instead of small-v4 and without the fresh
  within-problem confirmation that REC-S-065 asked for. This is an experimental upload, not a gate pass.
- The two judge questions were picked on Meghna's leaked dev split (RUN-S-072, report-only: S2 0.80, S1 0.70 dev
  WPA out of 16 looks). The dev split is used below only to choose between two indicators, which is allowed
  (corrections log 2026-10-12). Nothing shipped is fit on it: the threshold comes from train-main-v2 only.
- Known failure modes: per-model style offsets (S2: Olmo +0.81 SD across 217 cases), 20-problem noise, and
  gpt-oss runtime on the eval GPU (unmeasured).

## 1. Features (identical to RUN-S-072's prompts, `judge/judge_v1.py`)
- Judge `openai/gpt-oss-120b`, reasoning low, assistant turn opened on the final channel, the date line pinned
  to `Current date: 2026-10-13` (the offline run's date). P(yes) from the next-token distribution.
- Inputs: the E1 window the bundle already samples (K 4 × first 4,096 generated ids), decoded with the target's
  tokenizer, special tokens removed.
- S1 "general method, not small cases" and S2 "checks an intermediate or final result", both robust-direction,
  each averaged over the K samples. 8 one-token prompts per case. No drop rule.
- V = ½ (S1 + S2). agree = E1 forced-answer agreement (the modal-answer share among the K samples).
  VA = ½ (V + agree).

## 2. Arm choice (indicator comparison on dev, allowed use)
- Compute the dev WPA of V and of VA on the 20 mixed problems (RUN-S-072 answers, E1 dev features). Ship the higher;
  VA on a tie. Both values are reported, never as evidence of test performance.

## 3. Threshold (train-main-v2 only)
- τ by the prereg-sub2 §4 rule: leave-one-family-out over the 34 labelled train rows; each fold's τ from
  `prereg_eval.choose_tau(grid="mid")` (class-balanced, problem-weighted); τ = `tau_full` of the fold τs.
- Reported: train LOFO pb-acc, class-balanced pb-acc, AUROC; share predicted robust per model on train and dev
  (label-free); the per-model offset check (reported, not a veto, see §0).

## 4. Bundle `small-j1`
- small-v3-1's E1 sampling and global budget, unchanged, except that each call reserves judge time:
  reserve = min(½ share, 20 s + n × 6 s); sampling must end that much before the call deadline.
- Per call: sample E1 with the target → free it → load gpt-oss-120b (`device_map="cuda"`, no CPU offload) →
  judge every sampled case until the call deadline, one whole case at a time → free gpt-oss.
- Per case: judged → robust iff score ≥ τ. Sampled but not judged (deadline, load or judge error) → small-v4's RA
  rule (τ 0.49278798937, V4-FINAL normalizers). Not sampled → True. Never raises.
- Batch-invariant: a case's prediction depends only on its own text, its own samples and shipped constants.

## 5. What would count as a result
- The Codabench score of this upload alone says little (14 cases, ±2 cases is noise). The log is the measurement:
  gpt-oss load time, judge seconds per case, how many cases were judged, and the per-model predicted-robust share.

## Amendments
(none)
