# Pre-registration — trace indicators on the clean lab

**Agent: Meghna's agent**

Written 2026-10-12, before the labeling run and before any of T1–T4 is computed. The development split is not used. Nothing in this file is chosen from a score.

The labels these indicators are tested on do not exist yet. Byeolki stored no reasoning traces for this split, so the indicators are computed from the samples this labeling run saves. The four screen samples already stored for each of the 19 screen problems (token ids, chosen-token logprob, top-20 entropy, final answer) are kept as part of the k = 16. They were used to freeze the problem list. They were not used to choose T1–T4.

## Labels

For each of the 26 frozen problems and each of Qwen, Skywork, and DeepSeek:

- Original: 16 samples. On the 19 screen problems that is the 4 already stored plus 12 new samples. On the 7 byeolki problems it is 16 new samples. Byeolki's own 8 samples are not part of the 16.
- Distractor and rephrase: 10 new samples each.
- Cap 8,192. A sample that hits the cap is closed with a forced answer. Correct means the final answer equals the gold integer.
- `base_acc` is the mean of `correct` over the 16 original samples. `acc_distractor` and `acc_rephrase` are the means over their 10 samples.
- `drop` for a variant is `base_acc` minus that variant's accuracy. `max_drop` is the larger of the two drops.
- Robust if `max_drop` ≤ 0.10. Spurious if `max_drop` ≥ 0.25. Otherwise unlabeled.

A negative drop means the variant was answered more often than the original. It still enters `max_drop` as that negative number.

## Indicators

Each indicator is one number per (problem, model), from the original samples only. The distractor and the rephrase are used for the label and not for T1–T5.

The trace is the generated tokens. Top-20 entropy is the entropy of the renormalized top-20 next-token distribution at that position, in nats, the same quantity the screen stored as `entropy_top20`. Let `n` be the length of that entropy series. The window is the first `m = floor(n / 3)` positions. A sample with `m < 2` is left out of T1 and T2.

- **T1, uncertainty level.** Mean top-20 entropy over the window. The row's value is the unweighted mean of those sample means. Higher means more spurious.
- **T2, uncertainty slope.** Ordinary least squares slope of top-20 entropy on the position index `0, 1, ..., m-1` inside the window. The row's value is the unweighted mean of those slopes, in nats per token. A less negative slope means more spurious, so the indicator is the slope itself and is not flipped.
- **T3, self-correction rate.** On the decoded trace, case-insensitive, count non-overlapping matches of `but wait` (one or more whitespace characters), then the word `wait`, then the word `hmm`. The phrase is tried first, so a `but wait` is one match and not also a `wait`. Word boundaries apply, so `await` does not count. The row's value is `1000 * matches / tokens`, pooled over the original samples. Higher means more spurious.
- **T4, agreement.** Among the 16 final answers, missing answers included as their own category, the share that equal the most common answer. A tie for the most common answer does not change the share. Lower means more spurious.

T1 and T2 need a window of length at least 2. If no original sample has one, the row is missing for that indicator. T3 and T4 need all 16 original samples. A row that does not have them is missing, not filled in.

## Scoring

Two versions. The primary version z-scores each indicator within model. The raw version is secondary and cannot by itself make a candidate.

The z-score for a model is `(value - mean) / sample standard deviation`, with the usual `n - 1` denominator. The mean and the standard deviation are computed once, on the non-leaked rows of that model where the indicator is finite: `train-main-v2` where the same fields exist, plus the clean-lab rows. Unlabeled clean-lab rows are included. The development split is excluded. The constants are held fixed during the bootstrap and are not refit inside it. If `train-main-v2` has no computable rows for that model, the fit is the clean-lab rows only, and the report says so. If fewer than two finite rows exist, or the standard deviation is 0, that model is missing for that indicator.

These constants are for the test. They are not a normaliser that ships. A threshold that ships is fit on `train-main-v2` alone. If `train-main-v2` cannot compute the indicator, the indicator does not ship, even if it survives here.

The direction-aligned score is T1, T2, T3, and T5 as computed, and the negation of T4. Higher means more spurious on every indicator.

**Within-problem pairwise accuracy.** A problem qualifies when it has at least one robust row and one spurious row. A pair is one robust row and one spurious row of that problem. The pair is correct when the spurious row's aligned score is strictly greater. A tie is incorrect. The problem's accuracy is the fraction of its pairs that are correct. The reported accuracy is the unweighted mean of those problem accuracies.

**Overall.** On every labeled row, robust or spurious, unlabeled rows left out: AUROC of the aligned score, and balanced accuracy. The prediction for balanced accuracy is spurious when the aligned z-score is greater than 0. That threshold is fixed. On the raw secondary version the prediction is spurious when the aligned raw value is greater than the within-model median of the same non-leaked rows used for the z-score. The median is not chosen from the labels.

**Uncertainty.** Bootstrap by resampling problems, 2000 draws, seed 1234, percentile 95% interval. The one-sided p-value is the fraction of draws whose statistic is on the wrong side of the null, counting the observed equality: for pairwise accuracy and for AUROC, the fraction of draws at or below 0.5.

**Problem-only control.** Replace each row's indicator with the mean of that indicator on its problem, then recompute pairwise accuracy and AUROC. Pairwise accuracy on that control is 0, because every pair is a tie.

**Holm.** Two families on the primary z-scored version, each across T1–T5: pairwise accuracy, and AUROC. Balanced accuracy is reported with its interval and is not a third family. The raw version is computed the same way and is not a survival call. The correlation between T5 and T3 is reported and is not in either family. This range is amendment A1. The text above it was written for T1–T4.

An indicator survives when, on the z-scored pairwise accuracy, the point is above 0.5, the interval excludes 0.5, and the Holm p-value is below 0.05. That is the only survival call. AUROC is reported beside it. A raw survivor is not a candidate.

## Submission path

If an indicator survives: fit its threshold on `train-main-v2` first, then confirm on the clean lab. Only after that confirmation may the threshold be refit on `train-main-v2` plus the clean lab. Nothing from the development split is fit, stored, or shipped. No threshold, window, or sign is changed after seeing these scores.

## What the labeling run saves

Per sample, so that T1–T5 can be computed later with no GPU: the full text, the token ids, the chosen-token logprob, the top-20 entropy series, the natural answer, the forced answer, correctness, and truncation. The four existing screen samples already have token ids, logprobs, entropy, and the final answer. Their text is the decode of those ids. The 12 new original samples use a new seed, `9234 + (int(problem_id[:8], 16) % 1_000_000)`, because the screen seed with `n = 16` would not have contained the stored 4. Distractor samples add `1_000_003` to that seed, and rephrase samples add `2_000_003`.

The stability redraw is not part of T1–T5. It is k = 10 on the original text, seed `2234 + (int(problem_id[:8], 16) % 1_000_000)`, on five rows fixed by the order of `frozen_problems.csv`: Skywork on `49bd2edf1841c268` and `de06aa61e78c7081`, Qwen on `91883c920aecb6bc` and `24714d3485caa846`, DeepSeek on `330e5ea946c485e6`. The report is the absolute difference in accuracy between the labeling draw and the redraw.

## Amendment A1 — 2026-10-12, before any clean-lab score

T1–T4 are unchanged. Holm is now across T1–T5. Nothing here was computed on the clean lab. The labeling jobs were left running.

**T5, premature commitment.** Higher means more spurious.

On the decoded original trace, case-insensitive, find non-overlapping matches from left to right. At each position the first of these patterns that matches there is the claim, and the search resumes after it:

1. `the answer is`
2. `my answer is`
3. `final answer is`
4. `i'm confident`
5. `i am confident`
6. `im confident`
7. `i'm sure`
8. `the answer:`
9. `final answer:`
10. `\boxed{`
11. `answer:`

`answer:` is last, so `ANSWER:` counts, and it does not also count when a longer pattern already took that span. `so the answer is` counts once, as `the answer is`.

A match counts only when at least 200 generated tokens follow its end. The token index is the first generated token whose decoded prefix, using the saved token ids in order, reaches the match's end character. Remaining tokens are the tokens after that index. A sample's rate is `1000 * claims / n_tokens`. The row's value is the unweighted mean of those rates over the 16 original samples. A sample with no tokens makes the row missing. T5 needs all 16 original samples, as T3 and T4 do.

T5 uses the same within-model z-score as the others, fit on non-leaked rows only, and the same within-problem pairwise accuracy, overall AUROC, balanced accuracy, bootstrap, and problem-only control. The direction-aligned score is T5 itself.

Report the Pearson correlation of T5 with T3, on the raw values and on the z-scored values, over labeled clean-lab rows where both are finite. The interval is the same problem bootstrap, 2000 draws, seed 1234. That correlation is not a Holm test and cannot make a candidate.

Origin: this indicator was written after reading Siddhant's `oracle_v1` Qwen tails on `train-main-v2`. Those problems are non-leaked and are not in the clean lab. `oracle_v1` stores only the last 2,000 characters per sample (`text_tail`), so the openings were not read. The screen samples were not used to choose T5.
