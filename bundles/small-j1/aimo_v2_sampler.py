"""Batch-invariant HF sampler for Submission 2 (E1 = K 4 x cap 4,096; plan §1 items 1-2, item 11).

**Agent: Siddhant's agent** (workflow wf_bcbbc4157bedbf64, step bundle-loop). Copied byte-identically
into the bundle as `aimo_v2_sampler.py`. Imports the shared runtime (`aimo_v1_runtime` in the bundle,
`runtime` in the repo) and the shared feature module (`aimo_v2_features` / `features_v2`).

Why: HF batched sampling draws from one torch RNG for the whole batch, so a case's samples would
depend on its batch-mates (02-evaluation-discipline rule 5). Here generation is greedy
(`do_sample=False`) over a logits processor that draws the token itself by per-case Gumbel-max:

    warped = TopP(0.95)(TopK(40)(raw / T))        # T = 1.0, the label decoding (runtime.DECODING)
    token  = argmax(warped + Gumbel(seed_row, t, v))

with Gumbel noise from a counter-based splitmix64 hash of (row seed, step t, token id v), where
`seed_row = splitmix64(seed_case + k)` and `seed_case = int(sha256(problem)[:15], 16)` (the prereg
§2.1 case seed). Argmax of log-probs plus i.i.d. Gumbel noise is an exact draw from the warped
distribution, and it depends only on (problem, k, t). The processor also records the raw
(unwarped) log-prob of each chosen token from the same logits, which replaces a separate
teacher-forced pass (the train lps are vLLM raw sampled-token log-probs; parity is distributional).

GPU numerics (bf16, padding, batch shape) can still flip a near-tie, so sample-level identity
alone vs in a batch holds exactly on CPU fp32 (unit test) and is reported, not asserted, on GPU.

Public API:
    splitmix64(x) -> int, case_seed(problem) -> int, row_seed(seed_case, k) -> int,
    gumbel_ref(row_seed, t, v) -> float                       (pure-Python reference)
    gumbel_noise(row_seeds, t, idx) -> float64 tensor         (vectorized, torch int64)
    warp_select(scores, row_seeds, t) -> (chosen ids, raw log-probs)
    batch_size_for(model, max_len, n_jobs) -> int             (KV-aware, sliding-window aware)
    generate_rows(model, prompt_rows, row_seeds, cap, pad_id, deadline_ts, batch_size) -> (rows, stats)
    forced_answers(model, tok, prefixes, deadline_ts, batch_size) -> list[dict | None]
    sample_e1(model, tok, problems, gen_deadline_ts, total_deadline_ts, K, cap) -> dict
"""
from __future__ import annotations

import hashlib
import math
import time

try:  # bundle layout
    import aimo_v1_runtime as rt
except ImportError:  # repo layout (SIDDHANT_WORK/v1 on sys.path)
    import runtime as rt
try:
    import aimo_v2_features as fv
except ImportError:
    import features_v2 as fv

MASK64 = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15
_M1 = 0xBF58476D1CE4E5B9
_M2 = 0x94D049BB133111EB
TEMPERATURE = float(rt.DECODING["temperature"])
TOP_K = int(rt.DECODING["top_k"])
TOP_P = float(rt.DECODING["top_p"])
_TWO_M53 = 2.0 ** -53
VRAM_FRACTION = 0.55          # share of free VRAM the KV cache of one generate batch may use
PER_SEQ_OVERHEAD = 96 * 2**20  # recurrent/conv states, logits and processor temporaries per sequence
MAX_BATCH = 256


# --------------------------------------------------------------------------- hashing

def _signed(x: int) -> int:
    x &= MASK64
    return x - (1 << 64) if x >> 63 else x


def splitmix64(x: int) -> int:
    """splitmix64 finalizer on an unsigned 64-bit int (pure Python reference)."""
    z = (x + _GOLDEN) & MASK64
    z = ((z ^ (z >> 30)) * _M1) & MASK64
    z = ((z ^ (z >> 27)) * _M2) & MASK64
    return z ^ (z >> 31)


def case_seed(problem) -> int:
    """prereg-sub2 §2.1: int(sha256(problem text, utf-8).hexdigest()[:15], 16)."""
    return int(hashlib.sha256(str(problem).encode("utf-8")).hexdigest()[:15], 16)


def row_seed(seed_case: int, k: int) -> int:
    return splitmix64((int(seed_case) + int(k)) & MASK64)


def gumbel_ref(rs: int, t: int, v: int) -> float:
    """Gumbel(0, 1) noise for (row seed, step, token) - the reference for `gumbel_noise`."""
    x = splitmix64(splitmix64(rs ^ int(t)) ^ int(v))
    u = ((x >> 11) + 0.5) * _TWO_M53
    return -math.log(-math.log(u))


def _srl(z, s: int):
    """Logical right shift of an int64 tensor (torch `>>` is arithmetic)."""
    return (z >> s) & ((1 << (64 - s)) - 1)


def _mix_t(z):
    """splitmix64 on an int64 tensor (two's-complement wrap-around = mod 2**64)."""
    z = z + _signed(_GOLDEN)
    z = (z ^ _srl(z, 30)) * _signed(_M1)
    z = (z ^ _srl(z, 27)) * _signed(_M2)
    return z ^ _srl(z, 31)


def gumbel_noise(row_seeds, t: int, idx):
    """float64 Gumbel noise [B, C] for int64 row seeds [B] (signed form), step t, token ids [B, C]."""
    import torch

    st = _mix_t(row_seeds ^ int(t))
    x = _mix_t(st[:, None] ^ idx)
    u = (_srl(x, 11).to(torch.float64) + 0.5) * _TWO_M53
    return -torch.log(-torch.log(u))


# --------------------------------------------------------------------------- sampling step

def warp_select(scores, row_seeds, t: int):
    """One sampling step. scores: raw float logits [B, V]. Returns (chosen ids [B], raw log-probs [B]).

    Temperature -> TopK(40) -> TopP(0.95) with HF's semantics (TopP sorts ascending and removes
    tokens whose cumulative probability is <= 1 - top_p, keeping at least one), then Gumbel-max."""
    import torch

    raw = scores.float()
    k = min(TOP_K, raw.shape[-1])
    vals, idx = torch.topk(raw / TEMPERATURE, k, dim=-1)        # descending
    asc = vals.flip(-1)
    cum = torch.softmax(asc, dim=-1).cumsum(-1)
    remove = cum <= (1.0 - TOP_P)
    remove[..., -1] = False
    warped = vals.masked_fill(remove.flip(-1), -math.inf)
    pick = (warped.to(torch.float64) + gumbel_noise(row_seeds, t, idx)).argmax(-1)
    chosen = idx.gather(1, pick[:, None]).squeeze(1)
    lp = raw.gather(1, chosen[:, None]).squeeze(1) - torch.logsumexp(raw, dim=-1)
    return chosen, lp


def _processor(row_seeds, prompt_width: int):
    """LogitsProcessor that replaces the scores by a one-hot at the Gumbel-max token (built lazily
    so the module top level does not import transformers)."""
    import torch
    from transformers import LogitsProcessor

    class _GumbelCaseSampler(LogitsProcessor):
        def __init__(self):
            self.row_seeds = row_seeds
            self.prompt_width = prompt_width
            self.lps = []

        def __call__(self, input_ids, scores):
            t = int(input_ids.shape[1]) - self.prompt_width
            chosen, lp = warp_select(scores, self.row_seeds, t)
            self.lps.append(lp)
            out = torch.full_like(scores, -math.inf)
            out.scatter_(1, chosen[:, None], 0.0)
            return out

    return _GumbelCaseSampler()


# --------------------------------------------------------------------------- memory

def _kv_bytes_per_seq(model, max_len: int) -> int:
    """KV bytes of one sequence of `max_len` tokens: full-attention layers keep every token,
    sliding-window layers keep min(window, max_len), linear-attention layers keep a fixed state
    (covered by PER_SEQ_OVERHEAD). runtime._auto_batch counts only full layers, which
    underestimates Olmo-3 (8 full + 24 sliding layers) about 4x, so it is not used here."""
    cfg = getattr(model.config, "text_config", None) or model.config
    n_layers = int(cfg.num_hidden_layers)
    kv_heads = getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    per_tok_layer = 2 * int(kv_heads) * int(head_dim) * 2  # K and V, bf16
    window = getattr(cfg, "sliding_window", None) or max_len
    types = getattr(cfg, "layer_types", None) or ["full_attention"] * n_layers
    total = 0
    for t in types:
        t = str(t)
        if "full" in t:
            total += per_tok_layer * max_len
        elif "sliding" in t or "chunk" in t:
            total += per_tok_layer * min(int(window), max_len)
    return total


def batch_size_for(model, max_len: int, n_jobs: int) -> int:
    import torch

    n_jobs = max(1, int(n_jobs))
    if not torch.cuda.is_available() or rt._device_of(model).type != "cuda":
        return min(n_jobs, 64)
    free, _total = torch.cuda.mem_get_info()
    per_seq = _kv_bytes_per_seq(model, max_len) + PER_SEQ_OVERHEAD
    return max(1, min(MAX_BATCH, n_jobs, int(VRAM_FRACTION * free // max(1, per_seq))))


# --------------------------------------------------------------------------- generation

def generate_rows(model, prompt_rows, row_seeds, cap: int, pad_id: int, deadline_ts: float,
                  batch_size: int):
    """Sample one sequence per (prompt ids, row seed) up to `cap` new tokens.

    Rows are sorted by prompt length (stable), left-padded and batched. A batch that would start
    after `deadline_ts` is skipped; a running batch stops at the deadline (StoppingCriteria).
    Returns (rows in input order, stats); each row = dict(gen, lps, finished, truncated) where
    gen excludes the stop token, lps are raw log-probs of gen, and truncated = stopped by the
    deadline before the cap (or never started)."""
    import torch
    from transformers import LogitsProcessorList, StoppingCriteriaList

    n = len(prompt_rows)
    device = rt._device_of(model)
    stops = set(int(s) for s in (model.generation_config.eos_token_id or []))
    order = sorted(range(n), key=lambda j: len(prompt_rows[j]))
    stopper = rt._deadline_stop(deadline_ts)
    rows = [None] * n
    new_tokens, n_batches, t0 = 0, 0, time.time()
    bs = max(1, int(batch_size))
    with torch.inference_mode():
        for b0 in range(0, n, bs):
            batch = order[b0:b0 + bs]
            if time.time() >= deadline_ts:
                stopper.tripped = True
                for j in batch:
                    rows[j] = {"gen": [], "lps": [], "finished": False, "truncated": True}
                continue
            input_ids, mask = rt._left_pad([prompt_rows[j] for j in batch], pad_id, device)
            seeds = torch.tensor([_signed(row_seeds[j]) for j in batch], dtype=torch.long, device=device)
            proc = _processor(seeds, int(input_ids.shape[1]))
            out = model.generate(
                input_ids=input_ids, attention_mask=mask, do_sample=False, max_new_tokens=int(cap),
                logits_processor=LogitsProcessorList([proc]),
                stopping_criteria=StoppingCriteriaList([stopper]),
            )
            new = out[:, input_ids.shape[1]:].tolist()
            lps = torch.stack(proc.lps, 1).float().cpu().tolist() if proc.lps else [[] for _ in batch]
            n_batches += 1
            for r, j in enumerate(batch):
                toks, finished = [], False
                for tid in new[r]:
                    if tid in stops:
                        finished = True
                        break
                    toks.append(int(tid))
                rows[j] = {"gen": toks, "lps": [float(x) for x in lps[r][:len(toks)]],
                           "finished": finished, "truncated": (not finished) and len(toks) < int(cap)}
                new_tokens += len(toks) + int(finished)
            del out, proc, input_ids, mask
    gen_s = time.time() - t0
    return rows, {"gen_s": round(gen_s, 2), "new_tokens": new_tokens,
                  "tok_s": round(new_tokens / gen_s, 1) if gen_s > 0 else 0.0,
                  "deadline_tripped": bool(stopper.tripped), "batch_size": bs, "n_batches": n_batches}


def forced_answers(model, tok, prefixes, deadline_ts: float, batch_size: int):
    """Forced answer at the cap, as runtime.force_answers (suffix `forced_answer_suffix`, greedy
    <= FORCED_MAX_NEW_TOKENS, parse_answer) plus the answer log-confidence (runtime._answer_logconf,
    as lab_core._force). prefixes = list of (prompt_ids, generated ids truncated at the cap).
    Chunks are length-sorted; a chunk that would start after `deadline_ts` gets None entries."""
    seqs, texts = [], []
    for prompt_ids, gen_ids in prefixes:
        gen_text = tok.decode(list(gen_ids), skip_special_tokens=False)
        suffix = rt.forced_answer_suffix(gen_text)
        seqs.append(list(prompt_ids) + list(gen_ids) + rt.encode_prompt(tok, suffix))
        texts.append(gen_text + suffix)
    out = [None] * len(seqs)
    order = sorted(range(len(seqs)), key=lambda j: len(seqs[j]))
    bs = max(1, int(batch_size))
    for b0 in range(0, len(order), bs):
        chunk = order[b0:b0 + bs]
        if time.time() >= deadline_ts:
            break
        res = rt._greedy(model, tok, [seqs[j] for j in chunk], rt.FORCED_MAX_NEW_TOKENS, len(chunk))
        for j, (toks, lps) in zip(chunk, res):
            cont = tok.decode(toks, skip_special_tokens=False)
            lc = rt._answer_logconf(tok, toks, lps)
            out[j] = {"answer": rt.parse_answer(texts[j] + cont),
                      "logconf": lc if math.isfinite(lc) else None}
    return out


def sample_e1(model, tok, problems, gen_deadline_ts: float, total_deadline_ts: float,
              K: int = fv.K_EVAL, cap: int = fv.CAP_EVAL) -> dict:
    """E1 features for every problem of one are_robust call (prereg-sub2 §3.2-3.3).

    All K x n sequences go through as few generate batches as memory allows, then one batched
    forced-answer pass for the samples that did not finish within the cap. A case is `truncated`
    (-> the caller's fallback) if any of its samples was stopped or skipped by the deadline, or
    lacks its forced answer. Returns per-case dicts (input order) and call-level stats."""
    problems = [str(p) for p in problems]
    n = len(problems)
    prompt_ids = [rt.encode_prompt(tok, rt.build_prompt(tok, p)) for p in problems]
    seeds = [case_seed(p) for p in problems]
    jobs = [(i, k) for i in range(n) for k in range(int(K))]
    max_len = (max(len(x) for x in prompt_ids) if prompt_ids else 0) + int(cap) + 16
    bs = batch_size_for(model, max_len, len(jobs))
    rows, stats = generate_rows(model, [prompt_ids[i] for i, _ in jobs],
                                [row_seed(seeds[i], k) for i, k in jobs], cap, tok.pad_token_id,
                                gen_deadline_ts, bs)

    need = [j for j, r in enumerate(rows) if not r["truncated"] and not (r["finished"] and len(r["gen"]) <= cap)]
    t0 = time.time()
    forced = forced_answers(model, tok, [(prompt_ids[jobs[j][0]], rows[j]["gen"][:cap]) for j in need],
                            total_deadline_ts, bs) if need else []
    forced_s = time.time() - t0
    fmap = dict(zip(need, forced))

    decode = lambda ids: tok.decode(list(ids), skip_special_tokens=False)  # noqa: E731
    close_ids = rt.encode_prompt(tok, rt.THINK_CLOSE)
    cases = [{"seed_case": seeds[i], "truncated": False, "features": None, "error": None} for i in range(n)]
    prims = {i: [] for i in range(n)}
    for j, (i, k) in enumerate(jobs):
        r = rows[j]
        if cases[i]["truncated"]:
            continue
        if r["truncated"] or (j in fmap and fmap[j] is None):
            cases[i]["truncated"] = True
            continue
        fin = r["finished"] and len(r["gen"]) <= cap
        f = fmap.get(j)
        answer = rt.parse_answer(decode(r["gen"])) if fin else f["answer"]
        prims[i].append(fv.sample_primitives(r["gen"], r["lps"], r["finished"], answer, decode, close_ids,
                                             forced_logconf=None if fin else f["logconf"], cap=cap))
    for i in range(n):
        if cases[i]["truncated"]:
            continue
        try:
            feats = fv.case_features(prims[i])
            feats["mean_n_gen"] = sum(p["n_gen"] for p in prims[i]) / max(1, len(prims[i]))
            cases[i]["features"] = feats
        except Exception as exc:  # noqa: BLE001 - a feature error is a per-case fallback
            cases[i]["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    n_samples = len(rows)
    stats.update({
        "forced_s": round(forced_s, 2), "n_forced": len(need),
        "n_forced_missing": sum(1 for j in need if fmap.get(j) is None),
        "n_seqs": n_samples, "K": int(K), "cap": int(cap),
        "cap_hit_rate": round(sum(1 for r in rows if not r["finished"]) / n_samples, 3) if n_samples else 0.0,
        "n_truncated_cases": sum(1 for c in cases if c["truncated"]),
    })
    stats["tok_s_per_seq"] = round(stats["tok_s"] / max(1, min(n_samples, stats["batch_size"])), 2)
    return {"cases": cases, "stats": stats}
