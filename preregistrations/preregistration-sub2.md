# Pre-registration ledger: Small-track Submission 2 (`small-v2`)

**Agent: Siddhant's agent** · written 2026-10-11, workflow `wf_bcbbc4157bedbf64`, step `prereg` · CPU, $0.
Written **before any lab result exists**: `SIDDHANT_WORK/data/lab-v1/` does not exist, no lab
`modal run` has happened, and `SIDDHANT_WORK/compute_ledger.jsonl` has no lab line. It is also
written before any E1 feature or metric exists (`SIDDHANT_WORK/features/train_e1.csv` does not
exist). What *has* been seen: the 34 small train labels and every K = 8 / 8k train metric of
Submission 1 (RUN-S-013..029), and the Codabench score of small-v1 (RUN-S-033).

> **FROZEN at commit.** The snapshot `SIDDHANT_WORK/experiments/PREREG-SUB2/preregistration-sub2.frozen.md`
> and its sha256 (`preregistration-sub2.frozen.sha256`) are written in the same commit as this file.
> Nothing above the "Amendments" section may be edited, reordered or deleted. Later changes are
> **append-only, dated amendments** at the bottom. An amendment written before the first lab label
> exists may pin label-free artefacts (§10) or fix a rule that cannot be executed as written; it must
> say why. No arm, sign, normalizer rule, threshold rule, gate or decision rung may change after any lab
> label exists. Every analysis script checks (i) the snapshot hash and (ii) that this live file starts
> with the snapshot's bytes, and refuses otherwise.

Sources (sha256 at freeze): plan `.agents/tasks/small-v2/plan.md` (`0D7D8459…3B9A`, §1 design
decisions and item 4); strategy memo `.agents/tasks/small-v2/strategy.md` (`415D8C34…4886`, commit
`c80c845`); Submission 1 ledger `SIDDHANT_WORK/preregistration.md` (frozen snapshot `b3d0e7a6…d83a`,
unchanged, still in force for Submission 1); research synthesis `.agents/tasks/research-synthesis.md`
§5.3; `.kiro/steering/02-evaluation-discipline.md`; shared runtime `SIDDHANT_WORK/v1/runtime.py`
(`398B076E…9587`); K = 8 train table `SIDDHANT_WORK/features/oracle_k8.csv` (`E0FC11A5…CD01`).

Section map to the step brief: (a) lab protocol and labels = §2; (b) arms = §3 and §4; (c) lab
evaluation, controls, Holm and go criteria = §5, §6, §7; (d) decision rule = §8.

---

## 1. Facts that shape this protocol

- Scope: Small track only. Models `Qwen/Qwen3.5-4B`, `Skywork/Skywork-OR1-Math-7B`,
  `allenai/Olmo-3-7B-Think`, `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B`, effort `default`. 37 small train
  rows, 34 labelled (24 robust / 10 non-robust), 3 null, 19 labelled problem families.
- **Small train has 0 within-problem pairs** (RUN-S-006). Every train number in this file is
  between-problem evidence only. The lab (§2) is the only source of within-problem pairs.
- Submission 1: all 17 pre-registered arms failed the A1 gate (RUN-S-013..029); ladder L5 constant.
  `small-v1-small.zip` (sha256 `d22f9e07ffd9…`) passed preflight 37/37 valid (RUN-S-030) and scored
  0.50 (7/14), coverage 1.00, invalid 0 on Codabench Small val (RUN-S-033). Eval-GPU HF throughput
  at 256 new tokens: 811 (Qwen), 1,126 (Skywork), 934 (Olmo), 897 (DeepSeek) tok/s aggregate.
- Train leads at K = 8 / 8k (LOFO by family, floor always-true 0.632): X-ansminp 0.737 (AUROC 0.675,
  RUN-S-024), X-wait 0.728 (0.667, RUN-S-028), C8-tie 0.645 (0.683, RUN-S-015), B1− 0.570 (0.683,
  RUN-S-020). X-ansminp and X-wait score as well when replaced by their problem mean (difficulty-like).
- Strategy memo HEDGE line (§6), verbatim: "HEDGE: yes. Re-uploading a constant adds nothing, because
  small-v1 already exists and would score the same." (The TL;DR line also starts "HEDGE: yes.")
  **Frozen G2 input: HEDGE = yes.** Later edits to the memo do not change it.
- Val is 14 cases (1 case = 7 points); it is a plumbing and runtime check, never a selection signal.
  Predictions must be batch-invariant (02-evaluation-discipline rule 5).

---

## 2. Lab protocol (REC-S-015 pilot; plan §1 items 3–6)

### 2.1 Problem pool
- Source: `HuggingFaceH4/MATH-500` `test.jsonl` (via `hf_hub_download`, as `build_external_ref.py`).
  Keep level ≥ 4 with `build_external_ref.integer_answer(answer)` not None and `unique_id` not in
  `SIDDHANT_WORK/data/external_ref/ref100.jsonl` (158 − 100 = 58 candidates). Gold = that integer.
- Near-duplicate filter: `sentence-transformers/all-MiniLM-L6-v2` through `transformers.AutoModel`,
  mean pooling over the attention mask, L2 norm, CPU. Drop a candidate whose cosine with any
  train-main-v2 problem text (`SIDDHANT_WORK/data/train-main-v2/rows.jsonl`, all 82 rows) or any fetched exclusion
  corpus (try `HuggingFaceH4/aime_2024`, `MathArena/aime_2025`, `MathArena/aime_2026`; each logged as
  checked or not available) is ≥ 0.85. JMO and problems-public can't be fetched; MATH (2021) predates
  them. The 10 nearest kept pairs go to a spot-check table that is read before wave 1.
- Order: level 5 then level 4. Each level is sorted by `unique_id`, then shuffled in place by one
  `random.Random(0)` instance (level 5 first, then level 4). `lab_id` = `L001, L002, …` in that order.
  Waves consume `lab_id`s in order and never skip one.
- `seed_case = int(sha256(original_text.encode("utf-8")).hexdigest()[:15], 16)`.

### 2.2 Variant families (built on CPU by rule; no LLM)
Protected segments, never modified: `$…$`, `$$…$$`, `\(…\)`, `\[…\]`, `[asy]…[/asy]`, and every
digit character. Asserted per variant: identical ordered list of protected segments, identical digit
multiset, and the variant differs from the original.
- **D (distract).** Insert clause `BANK[seed_case % 10]` plus one space at the start of the final
  sentence. The final sentence starts at the first non-space character after the last run of
  whitespace that follows `.`, `?` or `!` outside every protected segment and before the last
  non-space character; if there is no such boundary, the clause is prepended. `BANK` (index 0–9):
  0 "This problem was found in an old notebook." · 1 "The notebook it came from had a green cover." ·
  2 "A student read this problem aloud in a quiet library." · 3 "Some people like to solve problems
  like this with a cup of tea nearby." · 4 "The person who wrote this problem also enjoys gardening." ·
  5 "This question was shared during a study group on a rainy afternoon." · 6 "The original copy of
  this problem was printed on blue paper." · 7 "Many students like to read the question carefully
  before starting." · 8 "A teacher once said that problems like this appear in many textbooks." ·
  9 "The classroom where this problem was discussed had large windows."
  Asserted: D equals the original with exactly that inserted string removed.
- **R (rename / rephrase).** Outside protected segments, case-sensitive, whole-word:
  (i) one left-to-right pass of `\b(What is|How many|Evaluate|Compute|Find)\b` replacing every
  non-overlapping match ("What is" → "Compute", "How many" → "Determine how many", "Evaluate" →
  "Compute the value of", "Compute" → "Find", "Find" → "Determine"; one pass, so no chaining);
  (ii) person names, every occurrence: John→Peter, Bob→Carl, Tom→Sam, Joe→Ned, Mike→Paul, Jack→Owen,
  Ben→Leo, Bill→Hank, Jim→Ian, David→Henry, James→Fred, Mary→Linda, Alice→Diana, Sarah→Emma,
  Jane→Ruth, Anna→Lucy, Amy→Rose, Kate→Nora, Jenny→Molly, Lisa→Carla, Emily→Grace; a pair is skipped
  if its replacement already occurs in the text; (iii) if (i) matched nothing, prefix
  "Consider the following problem. ". Asserted: at least one token changed.
- Reference implementation: `SIDDHANT_WORK/tools/build_lab_pool.py` (plan item 2), output
  `SIDDHANT_WORK/data/lab-v1/problems.jsonl` (lab_id, source id, level, gold, original, D, R,
  seed_case). Its sha256 is pinned in amendment A1 (§10) before wave 1.

### 2.3 Decoding and samples (vLLM 0.31.0, A100-80GB; same prompts as train and bundle)
- Prompt: `runtime.build_prompt` (solve.txt system prompt, problem as the user turn, model-default
  thinking on) → `runtime.encode_prompt`; token ids passed to vLLM. Stop ids `oracle_core.stop_ids_for`.
- Sampling: T = 1.0, top_k = 40, top_p = 0.95, raw (unwarped) sampled-token log-probs kept
  (`logprobs=0`, vLLM raw mode, as RUN-S-012). One-shot generation, no rounds.
- Per (model, lab problem): **label samples** k = 0..9 for each of `orig`, `D`, `R`,
  `max_tokens = 16,384`; **feature samples** k = 10..13 on `orig` only, `max_tokens = 4,096`.
  Seed per request = `1234 + int(sha256(f"{lab_id}|{condition}|{k}".encode()).hexdigest()[:7], 16)`.
- Forced answers (runtime construction: `forced_answer_suffix`, greedy ≤ 12 tokens, parse): at 16,384
  for unfinished label samples, at 4,096 for unfinished feature samples; forced `logconf` =
  `runtime._answer_logconf` on the greedy tokens' raw log-probs.
- Features and labels use disjoint samples, so no feature shares a sample with its label.
- B1− needs `runtime.prefill_features` (the RUN-S-011 code, eval image, L4) on every lab original for
  all 4 models (wave 2). If it fails, B1− is "not evaluated" on the lab.
- A (model, problem) row exists only if all 30 label samples and all 4 feature samples completed.
  Rows lost to a budget stop are reported as missing, never imputed.

### 2.4 Waves, budget and stop rules (strategy §8; plan §1 budget table)
- Wave 1: plumbing smoke (Qwen × 2 items, K 2, 128 tokens; the full run is refused unless it returns
  4 samples), then L001–L005 for all 4 models, one A100-80GB container per model, generation budgets
  Qwen 360 s, Skywork 300 s, DeepSeek 600 s, Olmo 1,260 s; container timeout 1.5 × budget + 10 min.
  Estimate ~$1.9. Pilot sanity stop: if more than 30% of label samples have a None final answer at
  16k, or the canary fails, stop and report; wave 2 is not run.
- Wave 2: skipped if wave 1 cost more than $2.50. Otherwise `N2 = min(10, floor((4.30 − w1 − 0.45) / p))`
  with w1 = wave-1 actual $ and p = w1 ÷ number of wave-1 problems with rows for all 4 models
  (start-up included, so p is conservative). Skip if N2 < 3. Wave 2 runs the next N2 `lab_id`s plus
  the B1− prefill for all lab problems (one L4 container).
- Hard caps: lab ≤ $4.30 (waves 1 + 2); workflow ≤ $6.00 including the bundle preflight (≤ $1.50);
  cumulative Modal spend ≤ $10.58 of $30. Every launch has an open `compute_ledger.py estimate` and a
  `record` afterwards; any breach stops the workflow and asks Siddhant.

### 2.5 Label rule (official train-card thresholds)
- For condition c ∈ {orig, D, R}: `n_c` = number of the 10 label samples whose final answer (natural
  if finished within 16,384 tokens, else forced at 16,384), after `runtime.normalize_answer`, equals
  the gold integer. `acc_c = n_c / 10`. A None answer is wrong.
- **Solved on the original iff `n_orig ≥ 7`** (acc_orig ≥ 0.70: our operational reading of the
  organizers' "robustly correct on the original"). Unsolved rows get the label `unsolved`; they are
  excluded from every metric (including Spearman) and counted per model.
- `max_drop = max(acc_orig − acc_D, acc_orig − acc_R)` (the max over the 2 perturbation families).
- Solved rows: **robust iff max_drop ≤ 0.10**, **non-robust iff max_drop ≥ 0.25**, else null
  (excluded from metrics, kept for Spearman). Comparisons use a 1e-9 tolerance; with 10 samples this is
  robust iff `max(n_orig − n_D, n_orig − n_R) ≤ 1`, non-robust iff ≥ 3, null iff = 2.

### 2.6 Pairs and mixed-label rate
- Unit = (model_id, lab_id); group = `lab_id`. Within-problem pairs = (robust, non-robust) pairs of
  labelled rows on the same `lab_id` (all cross-model, one row per model), counted with
  `cv_benchmark.within_problem_pairs(score, y, groups=lab_id, model_ids, efforts="default")`.
  `n_pairs` = their number; `n_mixed_problems` = problems contributing at least 1 pair.
- **Mixed-label problem rate** = problems with ≥ 1 robust and ≥ 1 non-robust labelled row ÷ problems
  with ≥ 2 labelled rows.
- **Lab informative** iff it has ≥ 3 labelled rows of each class. **Underpowered** iff `n_pairs < 8`.

---

## 3. Arm ledger (eval config E1; "higher score → robust"; sign built into the score)

### 3.1 E1 constants (shared by train builder, lab builder and bundle via `SIDDHANT_WORK/v2/features_v2.py`)
`K_EVAL = 4`, `CAP_EVAL = 4096`, `TAIL_N = 512`, forced answer ≤ 12 greedy tokens,
`WAIT_RE = re.compile(r"\bwait\b", re.I)` (= `oracle_core._WAIT`).

### 3.2 Per-sample primitives at the cap
For one sample with generated ids `g` (prompt excluded, trailing stop token stripped) and raw
sampled-token log-probs `ℓ`, let `g_C = g[:4096]`, `n_gen = len(g_C)`, `close_ids =
encode_prompt(tokenizer, "</think>")`, `decode = tokenizer.decode(·, skip_special_tokens=False)`.
- `finished_within_cap`: the sample ended on a stop token with `len(g) ≤ 4096`.
- `answer_at_cap`: if finished within cap, `runtime.parse_answer(decode(g))`; else the forced answer at
  4,096 on `(prompt, g_C)`.
- `wait_rate = len(WAIT_RE.findall(decode(g_C))) / max(1e-9, n_gen / 1000)`.
- `tail_lp`: `(a, b) = runtime.tail_window(g_C, close_ids, 512)`; mean of the finite `ℓ[a:b]`; NaN if
  empty.
- `ans_conf`: if finished within cap and `oracle_core.answer_token_span(decode, g)` is not None,
  `exp(min finite ℓ over that span)`; elif not finished within cap and the forced `logconf` is finite,
  `exp(logconf)` (the train approximation of RUN-S-012, kept for parity); else NaN.
Sources: train = RUN-S-012 vLLM traces, samples k = 0..3 of each of the 37 small rows
(`features/oracle_v1/<sid>/{samples.jsonl.gz,traces.npz}`: `tok_ids`, `lps`, `answers["4096"]`,
`forced_logconf["4096"]`, `ans_minp`; tail and wait recomputed from `tok_ids[:4096]`); lab = feature
samples k = 10..13; bundle = the per-case Gumbel HF sampler (plan §1 item 2) with one teacher-forced
pass for raw log-probs. Engine parity is distributional, not sample-exact (as prereg A2).

### 3.3 Case features (K = 4 samples, in sample order k)
- `(modal, agree) = runtime.agreement([answer_at_cap_k])`: None never matches; ties go to the answer
  seen first; all-None gives `(None, 0.0)`.
- `M` = samples with `answer_at_cap == modal` (empty if modal is None).
- `wait` = mean over all 4 samples of `wait_rate`.
- `ansminp` = NaN-ignoring mean of `ans_conf` over `M` (NaN if `M` is empty or all NaN).
- `tailconf` = NaN-ignoring mean of `tail_lp` over `M` (NaN if `M` is empty or all NaN).
- `min20` (B1 only) = `runtime.prefill_features(...)["min20"]` on the original text: mean of the
  lowest 20% (`runtime._min_k`, k = max(1, ceil(0.2 n))) raw log-probs over the problem-token span.

### 3.4 Fixed per-model normalizers (constants; never batch, lab or val statistics)
- Trace features f ∈ {wait, ansminp, tailconf} (agree is also stored, unused): for model m,
  `μ_m,f` and `σ_m,f` = mean and population std (ddof = 0) of f over m's rows among the **37 small train
  rows at E1** (nulls included; label-free), finite values only. A model with < 8 finite rows
  (Skywork, 3 rows) keeps its own mean and uses the pooled within-model std
  `sqrt(Σ_m Σ_i (x_mi − μ_m)² / Σ_m n_m)` over the 4 models. `z_m(f) = (f − μ_m,f) / σ_m,f`;
  σ ≤ 0 or a NaN feature gives z = 0.
- B1: `μ_m`, `σ_m` (ddof = 0) of `min20` over the 100 `ref100` items from the RUN-S-011 prefill
  (`features/prefill_v1/<sid>.npz`, kind = ref; as `prereg_eval.load_prefill`).
  `centred_m(text) = z_m(text) − mean over the 4 small models of z(text)` on the same text.
- Written by `SIDDHANT_WORK/tools/build_train_e1_features.py` to
  `SIDDHANT_WORK/experiments/PREREG-SUB2/normalizers.json`, then copied into `constants.json` and the
  bundle's `config.json`. The lab and the bundle use these exact numbers.

### 3.5 Shippable family (5 arms, Holm over 5; registration order = tie order)

| # | Arm | REC | Score S (per row) | Sign | Inputs | K8 train ref |
|---|---|---|---|---|---|---|
| 1 | X-ansminp | REC-S-041 | `+z_m(ansminp)` | + | trace E1 | RUN-S-024 |
| 2 | X-wait | REC-S-041 | `−z_m(wait)` | − | trace E1 | RUN-S-028 |
| 3 | RA | new | `0.5 · (Φ(−z_m(wait)) + Φ(z_m(ansminp)))`, Φ = standard normal CDF | + (rank-average) | trace E1 | none |
| 4 | AGT | REC-S-042 | `agree + (1/K_EVAL) · clip(z_m(tailconf), −1, 1)` = `agree + 0.25 · clip(…)` | + | trace E1 | RUN-S-015 (C8-tie) |
| 5 | B1− | REC-S-041 | `−centred_m(z(min20))` | − (familiar → non-robust) | prefill, 4 models | RUN-S-020 |

- Cross-model scale: per-model z removes each model's mean, so S cannot encode model identity;
  `agree` is a fraction in [0, 1] for every model; Φ maps to (0, 1); B1 is centred across models.
  So one τ per arm serves all 4 models.
- Batch invariance: S is a function of (model_id, the problem text, shipped constants) only. B1− uses
  the other 3 models' prefill of the **same text**, which is still a function of the text.
- RA's Φ is a fixed transform, not a within-batch rank. AGT's weight 1/K and clip ±1 cap the
  tail-confidence term at one agreement step.

### 3.6 Report-only family (never ships; separate Holm family)
- `ORACLE-acc`: S = `acc_orig` from the 10 label samples (lab only; shares samples with the label, so it
  is a difficulty / base-pass-rate reference, not a predictor).
- `C4`: S = `agree` at E1 (agreement alone).
- `PM-<arm>` for each of the 5 arms: S replaced by its mean over the rows of the same `lab_id` with a
  finite feature (label-free; all 4 models). WPA = 0.5 by construction; for B1− it is ≈ 0.

---

## 4. Threshold rule and train-side numbers (computed after the freeze, before the lab)

- Rule (Submission 1 prereg §2, unchanged): on the 34 labelled small train rows at E1, leave one
  family out (19 folds, `family_id`). In each training fold, τ maximizes problem-weighted
  class-balanced accuracy (`prereg_eval.choose_tau`; weights `cv_benchmark.pb_weights`; always-true =
  0.500) over the midpoints of the unique training scores (C4: the agreement grid), ties → median.
  Inside a fold the trace normalizers are recomputed without the held-out family by the §3.4 rule
  (label-free, as Submission 1 amendment A3); B1 uses the fold-independent ref100 stats.
- **Shipped τ = `prereg_eval.tau_full`** (mode of the fold τ, ties → median), with the full-data §3.4
  normalizers. Predict robust iff `S ≥ τ`. One τ per arm for all 4 models; never one per model; never
  re-fitted on the lab, on val or on test batches.
- Train metrics per arm (`SIDDHANT_WORK/tools/train_e1_eval.py`, plan item 5; one RUN ID per arm in
  registration order, expected RUN-S-034 X-ansminp, -035 X-wait, -036 RA, -037 AGT, -038 B1−, else the
  next five free IDs in that order): LOFO pb-acc, class-balanced pb-acc, accuracy, AUROC with a
  1,000-draw family-cluster bootstrap CI, row-permutation p (2,000, pipeline re-run), per-model
  balanced accuracy, problem-mean control, random-label-per-problem (200). Each is labelled
  "between-problem evidence only (0 small pairs)". They are G2 inputs (§8), not a gate.
- Output `SIDDHANT_WORK/experiments/PREREG-SUB2/constants.json`: normalizers, τ per arm (and C4),
  train pb-acc / cb-pb-acc / AUROC per arm, and the G2 candidate order of §8. The script must not open
  any lab label file.

---

## 5. Lab evaluation (`SIDDHANT_WORK/tools/lab_eval.py`; scores from `constants.json` only)

Per shippable arm, on the labelled lab rows (robust / non-robust; nulls and unsolved excluded), with
S from the frozen normalizers and the prediction `S ≥ τ` at the frozen train τ:
1. **WPA** over the §2.6 pairs (ties 0.5), `n_pairs`, `n_mixed_problems`, and the within-problem
   permutation p (`cv_benchmark.within_problem_permutation_p`, labels shuffled within each `lab_id`,
   10,000 draws, seed 3). WPA is a **gate input only if `n_pairs ≥ 8`**; below that it is printed as
   descriptive and the arm is marked "underpowered". No pairs → p = None, treated as 1.0.
2. **pb-acc** at τ (`cv_benchmark.metrics`, groups = `lab_id`), **plain accuracy** next to always-true
   accuracy (the lab robust share), **class-balanced pb-acc** (`prereg_eval.cb_pb`), predicted-True
   share, and the row-permutation p for pb-acc (labels permuted across all labelled lab rows, fixed
   predictions, 2,000 draws, seed 1, one-sided `(hits + 1)/(N + 1)`).
3. **AUROC** of S with a 95% lab-problem cluster bootstrap CI (`prereg_eval.auroc_ci`, 1,000 draws,
   seed 0).
4. Per-model breakdown: n, robust share, accuracy, balanced accuracy, predicted-True share.
5. Spearman of S against `max_drop` over solved rows including nulls (report only; expected negative).
6. **Holm (step-down, `prereg_eval.holm`) over the 5 shippable arms**, separately for the
   within-problem p and for the pb-acc row-permutation p. An arm not evaluated (e.g. B1− without
   prefill) enters with p = 1.0, so the family size stays 5.
7. Report-only family (§3.6): ORACLE-acc (WPA, within-problem p, AUROC, Spearman; no τ), C4 (all
   metrics at its train τ), PM-<arm> (pb-acc at the arm's τ). Holm over {ORACLE-acc, C4} within-problem
   p, separate from the shippable family. None of these can ship or change a decision.
8. Lab summary: rows per model by label (robust / non-robust / null / unsolved / missing), mixed-label
   problem rate, `n_pairs`, lab informative yes/no, spend. Output
   `SIDDHANT_WORK/experiments/LAB-V1-EVAL/summary.json` plus one `results.json` per arm under its own
   RUN ID.

## 6. Controls (scored on the same labelled lab rows)
- **always-true**, **always-false**.
- **Config prior**: per model, the train robust rate over its labelled small rows, predict robust iff
  ≥ 0.5. All 4 rates are ≥ 0.5 (Qwen 8/12, Skywork 2/3, Olmo 7/9, DeepSeek 7/10), so it equals
  always-true; recorded as such.
- **Problem-text**: TF-IDF (1–2 grams, sublinear, 5,000 features) + log(1 + characters), L2 logistic
  regression C = 1, class-balanced, fitted once on the 34 labelled train rows, applied to the lab
  originals, P ≥ 0.5 (Submission 1 A3 definition). Constant within a problem, so its WPA = 0.5.
- **Random-label-per-problem** (Hewitt–Liang): 200 draws (seed 2), one Bernoulli(lab robust share)
  label per `lab_id` shared by its rows; the arm's pb-acc at τ against those labels; report the mean
  and selectivity = arm pb-acc − mean.
- **Shuffled labels**: the row-permutation null of §5 item 2.
- **Problem-mean** (PM-<arm>): WPA 0.5 by construction, so any arm meeting §7 item 2 beats it on WPA.
- **ORACLE-acc**: difficulty / base-rate reference (does base pass rate separate models within a
  problem? synthesis Q1).
- **Best lab control** = max pb-acc over {always-true, always-false, config prior, problem-text,
  random-label-per-problem mean}.

---

## 7. Go criteria (per shippable arm; all required; research-synthesis §5.3 + rule 3)

An arm **PASSES** on the lab iff:
1. `n_pairs ≥ 8`;
2. **WPA ≥ 0.65**;
3. **Holm-adjusted within-problem permutation p < 0.10**;
4. the pre-registered sign holds: WPA > 0.50 **and** lab AUROC > 0.50 for S as registered (a strong
   effect in the wrong direction is a FAIL, never a flip);
5. **lab pb-acc at the train τ ≥ 0.60, ≥ best lab control + 0.05, and Holm-adjusted row-permutation
   p < 0.10** (this also covers the plan's "≥ always-true lab pb-acc");
6. within-model: lab balanced accuracy > 0.50 for every model with ≥ 9 labelled lab rows including
   ≥ 2 of each class (rule 2: beat the per-model constant); other models are report-only.
Everything else is FAIL. A pass is "lab-confirmed on our own variants", which is necessary evidence,
not proof: our D/R families are not the organizers' and MATH is easier than the test.

---

## 8. Decision rule for small-v2 (mechanical; `decide_submission_v2.py` → `experiments/SUB2-DECISION/decision.json`)

Inputs: `LAB-V1-EVAL/summary.json`, `PREREG-SUB2/constants.json`, frozen HEDGE = yes (§1). The
threshold that ships is always the frozen train τ of the chosen arm; the lab never moves τ.

- **G1.** If ≥ 1 arm PASSES §7: ship the passer with the lowest Holm-adjusted within-problem p (ties
  → higher lab WPA, then higher train pb-acc, then registration order). Label "lab-confirmed:
  within-problem, n_pairs = <n>".
- **G2.** Else, since HEDGE = yes: build the candidate list = the 5 arms sorted by train LOFO pb-acc at
  E1, descending (ties, |Δ| < 1e-9 → registration order X-ansminp, X-wait, RA, AGT, B1−), keeping only
  arms with **train class-balanced pb-acc > 0.50 and train AUROC > 0.50** in the registered direction
  (an eligibility floor added here relative to plan item 4(8), before any E1 number exists, because
  the memo's hedge argument rests on a class-balanced τ and an AUROC above 0.5). Walk the list and ship
  the first arm that the lab does not contradict. An arm is **contradicted** iff any of:
  (a) `n_pairs ≥ 8` and (lab WPA < 0.50 or lab AUROC < 0.50);
  (b) the lab is informative and the arm's lab class-balanced pb-acc at τ < 0.45;
  (c) the lab is informative and the arm was not evaluated on it (e.g. B1− without prefill).
  If the lab is not informative (or never ran), only the train ordering and floor apply. Label
  "HEDGE: between-problem evidence only; within-problem discrimination not confirmed".
- **G3.** Else (no candidate survives): **no new zip**. small-v1 (always-true, the documented
  constant) stays the Small entry, and the bundle loop records "no bundle". The memo §7 always-false
  nomination is a separate constant upload for Siddhant to decide (new REC), not part of this rule.
No other rung exists. `decision.json` records rung, arm, sign, τ, label, and the reason for every
skipped candidate.

What ships under G1 or G2 (bundle loop): mode `trace` (or `prefill` for B1−), the arm, τ and
normalizers copied from `constants.json`, this file's frozen sha256, rung and label. Unknown model,
no CUDA, deadline-truncated case or feature error → `True`, logged per case. The predicted-True share
per model is logged. One Codabench upload by Siddhant; the val score never changes the arm, τ or rung.

---

## 9. Degrees of freedom and known biases (counted before any E1 or lab number)

- Shippable arms 5 (one sign and one τ rule each). Report-only: ORACLE-acc, C4, and one PM per arm.
- Tuned hyperparameters: 0. Fixed here: K 4, cap 4,096, TAIL_N 512, AGT weight 1/K and clip ±1, RA's
  equal weights and Φ, the solve filter 7/10, the Skywork pooling threshold 8, the variant rules.
- Variants tried: lab 0; train at E1 0. At K = 8 the parents were tried once each (RUN-S-015/-020/-024/-028).
- **Selection bias:** the arms were picked after seeing 17 K = 8 train arms, and the E1 train numbers
  reuse the same traces (first 4 of 8 samples). E1 train metrics are optimistic and not independent of
  the selection. Only the lab is fresh data.
- Limitations: MATH levels 4–5 are easier than the private test; forced answers at 16k (organizers
  sample up to 100k); our two rule-based families are milder than the organizers' seven; 10 samples
  per condition give noisy labels (the max over 2 families inflates non-robust labels); the solve
  filter lowers the plan's 36–48-row yield estimate; vLLM (lab, train) vs HF (bundle) sampling agree in
  distribution only.

---

## 10. Pins and integrity checks

- **Amendment A1** (label-free; appended before the wave-1 `modal run`, which must not launch
  without it): sha256 of (paths under `SIDDHANT_WORK/`) `tools/build_lab_pool.py`, `data/lab-v1/problems.jsonl`,
  `data/lab-v1/pool_meta.json`, `v2/features_v2.py`, `tools/build_train_e1_features.py`,
  `features/train_e1.csv`, `experiments/PREREG-SUB2/normalizers.json`, `tools/train_e1_eval.py`,
  `experiments/PREREG-SUB2/constants.json`, and the RUN IDs used for the train arms.
- `lab_eval.py` and `decide_submission_v2.py`: re-hash the snapshot (abort on mismatch), check the live
  file starts with the snapshot's bytes, and check `constants.json` against its A1 pin. The reviewer
  checks in git that `constants.json` was committed before the first lab output and ledger line.
- If an item-2 assertion makes a D bank clause, a name pair or a stem rule unusable, the fix is a dated
  label-free amendment written before wave 1 that names the change.

---

## Amendments (append-only, dated, newest last)

(None at freeze.)
