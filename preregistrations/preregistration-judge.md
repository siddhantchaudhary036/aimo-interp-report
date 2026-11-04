# Pre-registration: LLM-judge narrow features over E1 traces (REC-S-064, run RUN-S-071)

**Agent: Siddhant's agent** · written 2026-10-13, before any judge output existed. Frozen copy:
`SIDDHANT_WORK/experiments/PREREG-JUDGE/`. Code sha256 prefixes: `judge/judge_v1.py` d5a5e42a2d6e,
`tools/eval_judge.py` 7ad47dc1013a, `tools/modal_judge.py` 56e1c0f4866c, inputs `data/judge-v1/items.jsonl.gz`
1ea4f441d314.

## 1. Why
- Siddhant's idea: an LLM reads the whole 4k-token reasoning text, while counters (wait rate) and logprob
  scalars see only fragments. A judge may pick up pattern-guessing, misreading, and above all whether the
  K samples agree in approach. That last one is a text-level estimate of run-to-run spread, which is what the
  label mostly measures (RUN-S-070).
- Test it on the data we have, cheaply, before deciding whether it can become a bundle member.

## 2. Judge and inputs
- Judge: Qwen/Qwen3.5-4B, thinking off (cached on the eval image, so it could ship). vLLM 0.31.0, bf16, greedy.
- Inputs: the E1 window the bundle uses, K 4 samples × first 4,096 generated ids, decoded with each target's
  tokenizer, special tokens removed (`tools/judge_prep.py`).
  - train-main-v2 small rows: 37 cases (oracle_v1 traces k 0–3), 34 labelled.
  - Meghna's development split: 180 cases (60 leaked problems × Qwen/Skywork/DeepSeek, RUN-S-068 traces).
    Labelled rows: base_zero False and label robust/spurious, 105 rows; 20 problems have both labels.
    Development-only: indicators are compared, nothing is fit (corrections log 2026-10-12). Disclosed in the report.
- One prompt per (case, question[, sample]), the question after the shared prefix. P(yes) = p(Yes)/(p(Yes)+p(No))
  over the single-token spellings, from the top-20 next-token logprobs.

## 3. Features (frozen in `judge_v1.py`)
| id | sees | question (short) | yes means |
|---|---|---|---|
| C1 | all 4 | same overall approach | robust |
| C2 | all 4 | same values for shared key intermediate quantities | robust |
| C3 | all 4 | heading to the same final answer | robust |
| C4 | all 4 | most attempts reach a definite candidate answer in the excerpt | robust |
| S1 | each | general method, not small cases + extrapolation | robust |
| S2 | each | checks an intermediate or final result | robust |
| S3 | each | restates and uses every condition correctly | robust |
| S4 | each | guesses a pattern without justification | fragile |
| S5 | each | relies on a recalled known answer or famous result | fragile |
| S6 | each | misreads or is confused by wording, names, irrelevant details | fragile |

- Case value of a question: its robust-direction probability (1 − P(yes) for fragile ones); S-questions are
  averaged over the 4 samples.
- Label-free drop rule: a question is dropped from every arm if more than 90% of all 217 cases sit within 0.1 of
  0 or 1.
- Arms (Holm family of 3, order J10, Jx, Jp): J10 = mean of the kept 10; Jx = mean of C1–C4; Jp = mean of S1–S6.
  Per-question results are report-only.
- Siddhant's band: score > 0.7 → robust, < 0.3 → non-robust, otherwise unsure → fall back to small-v4's RA call.
  Reported for coverage and accuracy; it is fixed, not fit.

## 4. Metrics
- Primary: development WPA on the 20 mixed problems (robust row scores above spurious row; ties 0.5; mean over
  problems), within-problem label-permutation p (10,000 draws, seed 1), Holm over the 3 arms.
- Also: development AUROC (105 rows); train AUROC (34 rows, between-problem only); band coverage and accuracy;
  the per-model offset gate on all 217 cases (every model's mean within 0.3 pooled within-model SD of the pooled
  mean); per-model score distributions.
- Baselines on the same cases: RA as shipped in small-v4 (V4-FINAL constants), E1 forced-answer agreement, and
  the finished share at 4,096.

## 5. Decision
- An arm passes if all hold: (a) dev WPA ≥ 0.60 and Holm p < 0.10; (b) dev WPA ≥ RA's and ≥ agreement's dev WPA;
  (c) offset gate passes; (d) train AUROC > 0.50. The first passing arm in the order J10, Jx, Jp is the lead.
- PASS means "candidate member": the dev split is leaked, so shipping needs a fresh non-leaked confirmation
  under a new pre-registration. Nothing is shipped from this run.
- FAIL is logged as a negative result. Next iteration, chosen now:
  - if every arm has dev WPA < 0.55, try a stronger judge on the same prompts (gpt-oss-120b low) to separate
    "the trace has no information" from "the 4B judge can't read it";
  - if an arm reaches 0.55–0.60 or fails only on (b)–(d), refine the questions toward the cross-sample ones and
    re-register before running again.

## 6. Disclosure
- During the CPU plumbing check (random fake answers, deleted afterwards), the baseline WPAs on the 20 dev
  problems were printed: RA 0.500, agreement 0.6625, finished share 0.5375. The questions, directions and arms
  were written before that, and nothing changed after it. Criterion (b)'s bar is therefore known: 0.6625.

## 7. Degrees of freedom
- 10 fixed questions, 3 arms, 1 fixed band, no fitted parameter. One judge model. No tuning on dev or val.

## Amendments
### A1 (2026-10-13, after RUN-S-071 failed; written before any RUN-S-072 output)
- RUN-S-071 (Qwen3.5-4B judge) failed: dev WPA J10 0.525, Jx 0.525, Jp 0.450; offset gate failed. Every arm is
  below 0.55, so §5's pre-registered next step applies: the same prompts with a stronger judge.
- RUN-S-072: judge `openai/gpt-oss-120b`, reasoning effort low, the assistant turn opened directly on the final
  channel (`<|channel|>final<|message|>`) so the next token is the answer. vLLM 0.31.0 on H100. Everything else
  is unchanged: questions, directions, drop rule, arms, metrics, decision criteria (a)–(d), band.
- Purpose: separate "the trace has no within-problem information" from "a 4B judge can't read it". A pass would
  still need a fresh non-leaked confirmation and an eval-time cost check (gpt-oss is 62 GiB; Olmo plus gpt-oss
  don't fit at once, so the judge would run after the target is freed).
- `eval_judge.py` change: the judge name in results.json is read from the run's info.json (reporting only).
