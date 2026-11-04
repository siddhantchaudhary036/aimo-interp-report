#!/usr/bin/env python3
"""Step C oracle core (REC-S-023 oracle sampling, REC-S-021 throughput). **Agent: Siddhant's agent**.

The per-model work of the Modal app `modal_oracle.py`, kept here so the pure helpers are unit
tested on CPU (`SIDDHANT_WORK/tests/test_oracle_core.py`). Top level is stdlib only (the Modal
local entrypoint imports it). Prompts, answer parsing, forced-answer suffixes, stop ids and the
tail window come from `SIDDHANT_WORK/v1/runtime.py`, the module the bundle ships (parity).

Oracle sampling (vLLM):
  * K samples per train row at the labelling decoding (T=1.0, top_k 40, top_p 0.95), thinking on,
    generated in ROUNDS of new tokens (2k, 2k, 4k, 8k, 8k, 8k -> checkpoints 2k/4k/8k/16k/24k/32k).
    Each continuation round feeds prompt + tokens-so-far back as token ids, so the trace is one
    sample from the same distribution; rounds give a budget check point and a resumable state.
  * Prompts are encoded with `runtime.load_tokenizer` (fixes the DeepSeek tokenizer bug) and
    passed as token ids; vLLM never tokenizes or detokenizes (`detokenize=False`).
  * Truncated agreement: at each cap in TRUNC_CAPS, every sample still unfinished gets a forced
    answer: prompt + first `cap` tokens + `runtime.forced_answer_suffix` -> greedy <= 12 tokens.
    Samples unfinished at the end (32k, or stopped by the wall-clock budget) get the "full" one.
  * Per sample we keep every generated token id and its raw sampled-token log-prob (vLLM
    `logprobs=0`, raw logprobs mode), so R1/R2/R5 features at any cap <= 32k are computable
    offline (`build_oracle_features.py`).
  * Seeds: one request per sample, seed = 1234 + row_idx + 1000*k + 100000*round
    (prereg says "1234 + row index" for an n=8 request; per-sample requests avoid any risk of
    identical children and keep resume simple; parity with HF is distributional anyway).

HF timing (eval stack, REC-S-021): `hf_timing_model` loads the model with `runtime.load_model`
and times `runtime.sample_capped` at a few (batch, cap) settings under a deadline.
"""
from __future__ import annotations

import gzip
import json
import math
import re
import sys
import time
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
K_DEFAULT = 8
ROUNDS = (2048, 2048, 4096, 8192, 8192, 8192)
TRUNC_CAPS = (2048, 4096, 8192, 16384)
FULL = "full"
BASE_SEED = 1234
FORCED_MAX_NEW = 12
HF_FALLBACK_K = 4
HF_FALLBACK_CAPS = (2048, 4096, 8192)
_WAIT = re.compile(r"\bwait\b", re.I)
_ANSWER_TAG = re.compile(r"ANSWER:")


def _runtime():
    v1 = str(WORK / "v1")
    if v1 not in sys.path:
        sys.path.insert(0, v1)
    import runtime  # noqa: PLC0415

    return runtime


def checkpoints(rounds=ROUNDS) -> list[int]:
    out, c = [], 0
    for r in rounds:
        c += int(r)
        out.append(c)
    return out


def sample_seed(row_idx: int, k: int, rnd: int) -> int:
    return BASE_SEED + int(row_idx) + 1000 * int(k) + 100000 * int(rnd)


# --------------------------------------------------------------------------- pure helpers

def token_index_at_char(decode, toks, char_pos: int) -> int:
    """Index of the token whose decoded text covers character `char_pos` of `decode(toks)`:
    the smallest i with len(decode(toks[:i + 1])) > char_pos (binary search). len(toks) if none."""
    toks = list(toks)
    if not toks or len(decode(toks)) <= char_pos:
        return len(toks)
    lo, hi = 1, len(toks)
    while lo < hi:
        mid = (lo + hi) // 2
        if len(decode(toks[:mid])) > char_pos:
            hi = mid
        else:
            lo = mid + 1
    return lo - 1


def answer_token_span(decode, toks):
    """[s, e) of the final-answer tokens in a finished trace, or None.

    Mirrors `runtime.parse_answer`: look after the last `</think>`, take the last `ANSWER:` (else
    the last `\\boxed`), skip spaces; the span starts at the token covering the first answer
    character and ends before the first later token containing a newline (at least one token),
    like `runtime._answer_logconf`."""
    toks = list(toks)
    text = decode(toks)
    base = text.rindex("</think>") + len("</think>") if "</think>" in text else 0
    post = text[base:]
    tags = list(_ANSWER_TAG.finditer(post))
    if tags:
        start = base + tags[-1].end()
    else:
        b = post.rfind("\\boxed")
        if b < 0:
            return None
        start = base + b
    while start < len(text) and text[start] in " \t":
        start += 1
    if start >= len(text):
        return None
    s = token_index_at_char(decode, toks, start)
    if s >= len(toks):
        return None
    e = s + 1
    while e < len(toks) and "\n" not in decode([toks[e]]):
        e += 1
    return s, e


def find_subseq_last(ids, pat) -> int | None:
    """Start index of the last occurrence of `pat` in `ids` (None if absent)."""
    ids, pat = list(ids), list(pat)
    if not pat:
        return None
    for j in range(len(ids) - len(pat), -1, -1):
        if ids[j:j + len(pat)] == pat:
            return j
    return None


def strip_stop(ids, lps, stops):
    """Drop a trailing stop token (vLLM returns it in token_ids; runtime excludes it)."""
    ids, lps = list(ids), list(lps)
    if ids and ids[-1] in stops:
        ids.pop()
        lps.pop()
    return ids, lps


def _finite(x):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else x


def summarize_sample(rt, tok, seq: dict, close_ids, prompt_ids) -> dict:
    """Per-sample record (no arrays): counts, answers per cap, R2/R5 inputs."""
    decode = lambda ids: tok.decode(list(ids), skip_special_tokens=False)  # noqa: E731
    toks, lps = seq["toks"], seq["lps"]
    n = len(toks)
    text = decode(toks)
    think_end = find_subseq_last(toks, close_ids)
    ts, te = rt.tail_window(toks, close_ids, 512)
    tail = [v for v in lps[ts:te] if v is not None and math.isfinite(v)]
    rec = {
        "row_idx": seq["row"], "k": seq["k"], "n_tokens": n, "finished": bool(seq["finished"]),
        "budget_stopped": bool(seq.get("budget_stopped", False)),
        "n_prompt_tokens": len(prompt_ids), "think_end": think_end, "tail_start": ts, "tail_end": te,
        "tail_conf": (sum(tail) / len(tail)) if tail else None,
        "answer_natural": rt.parse_answer(text) if seq["finished"] else None,
        "text_tail": text[-2000:],
        "n_wait": {}, "answers": {}, "forced": {}, "forced_logconf": {},
    }
    for c in list(TRUNC_CAPS) + [FULL]:
        cap_n = n if c == FULL else min(int(c), n)
        rec["n_wait"][str(c)] = len(_WAIT.findall(decode(toks[:cap_n]))) if cap_n < n else len(_WAIT.findall(text))
        f = seq["forced"].get(str(c))
        if seq["finished"] and (c == FULL or n <= int(c)):
            rec["answers"][str(c)] = rec["answer_natural"]
            rec["forced"][str(c)] = False
        elif f is not None:
            rec["answers"][str(c)] = f["answer"]
            rec["forced"][str(c)] = True
            rec["forced_logconf"][str(c)] = _finite(f.get("logconf"))
        else:
            rec["answers"][str(c)] = None
            rec["forced"][str(c)] = None  # not computed
    span = answer_token_span(decode, toks) if seq["finished"] else None
    if span:
        a = [v for v in lps[span[0]:span[1]] if v is not None and math.isfinite(v)]
        rec.update(ans_tok_start=span[0], ans_tok_end=span[1],
                   ans_lp_sum=sum(a) if a else None, ans_minp=math.exp(min(a)) if a else None)
    else:
        rec.update(ans_tok_start=None, ans_tok_end=None, ans_lp_sum=None, ans_minp=None)
    return rec


# --------------------------------------------------------------------------- engine (GPU)

def stop_ids_for(rt, model_id: str, tok) -> list[int]:
    """runtime.stop_token_ids without loading weights: generation_config eos, config eos (also
    text_config), tokenizer eos and <|im_end|>."""
    from types import SimpleNamespace

    from transformers import AutoConfig, GenerationConfig

    try:
        gcfg = GenerationConfig.from_pretrained(model_id, local_files_only=True)
    except Exception:  # noqa: BLE001 - Qwen3.5 / DeepSeek ship no generation_config.json
        gcfg = None
    ids = set(rt.stop_token_ids(SimpleNamespace(generation_config=gcfg), tok))
    try:
        cfg = AutoConfig.from_pretrained(model_id, local_files_only=True)
        for c in (cfg, getattr(cfg, "text_config", None)):
            v = getattr(c, "eos_token_id", None) if c is not None else None
            if v is not None:
                ids.update(v if isinstance(v, (list, tuple)) else [v])
    except Exception:  # noqa: BLE001
        pass
    return sorted(int(i) for i in ids)


def _is_multimodal(model_id: str) -> bool:
    from transformers import AutoConfig

    try:
        return getattr(AutoConfig.from_pretrained(model_id, local_files_only=True), "vision_config", None) is not None
    except Exception:  # noqa: BLE001
        return False


def make_engine(model_id: str, max_len: int, info: dict):
    """vLLM engine, trying lighter configs first. Returns LLM or None (info['engine_errors'])."""
    import gc

    from vllm import LLM

    base = dict(model=model_id, dtype="bfloat16", max_model_len=int(max_len), gpu_memory_utilization=0.90,
                enable_prefix_caching=True, seed=BASE_SEED, generation_config="vllm")
    if _is_multimodal(model_id):
        base["limit_mm_per_prompt"] = {"image": 0, "video": 0}
    variants = [dict(base, skip_tokenizer_init=True), dict(base),
                dict(base, enable_prefix_caching=False, enforce_eager=True)]
    errors = []
    for v in variants:
        t0 = time.time()
        try:
            llm = LLM(**v)
        except Exception as exc:  # noqa: BLE001 - try the next variant, then the HF fallback
            errors.append(f"{sorted(set(v) - set(base)) or 'base'}: {type(exc).__name__}: {str(exc)[:400]}")
            print(f"[{model_id}] vLLM init failed: {errors[-1]}", flush=True)
            gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
            continue
        info.update(engine="vllm", engine_init_s=round(time.time() - t0, 1),
                    engine_kwargs={k: v[k] for k in v if k != "model"})
        info["engine_errors"] = errors
        return llm
    info["engine_errors"] = errors
    return None


def _out_ids_lps(out):
    ids = [int(t) for t in out.token_ids]
    if out.logprobs is None:
        return ids, [float("nan")] * len(ids)
    lps = []
    for tid, d in zip(ids, out.logprobs):
        e = d.get(tid) if hasattr(d, "get") else None
        lps.append(float(e.logprob) if e is not None else float("nan"))
    return ids, lps


def force_answers_vllm(llm, rt, tok, stops, items) -> list[dict]:
    """items: (prompt_ids, gen_prefix_ids). Same construction as runtime.force_answers."""
    from vllm import SamplingParams

    if not items:
        return []
    prompts, texts = [], []
    for p, g in items:
        gt = tok.decode(list(g), skip_special_tokens=False)
        suf = rt.forced_answer_suffix(gt)
        prompts.append({"prompt_token_ids": list(p) + list(g) + rt.encode_prompt(tok, suf)})
        texts.append(gt + suf)
    sp = SamplingParams(temperature=0.0, max_tokens=FORCED_MAX_NEW, logprobs=0, stop_token_ids=list(stops),
                        detokenize=False, skip_special_tokens=False)
    outs = llm.generate(prompts, sp, use_tqdm=False)
    res = []
    for t, o in zip(texts, outs):
        ids, lps = strip_stop(*_out_ids_lps(o.outputs[0]), set(stops))
        cont = tok.decode(ids, skip_special_tokens=False)
        res.append({"answer": rt.parse_answer(t + cont), "logconf": _finite(rt._answer_logconf(tok, ids, lps))})
    return res


def _save_json_gz(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump(obj, fh)
    tmp.replace(path)


def _load_json_gz(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def run_oracle(model_id: str, rows: list[dict], out_dir: Path, state_dir: Path, K: int = K_DEFAULT,
               rounds=ROUNDS, trunc_caps=TRUNC_CAPS, budget_s: float = 1200.0, commit=lambda: None,
               fresh: bool = False) -> dict:
    """Oracle sampling for one model. rows: dicts with row_idx, problem, problem_hash, family_id.
    Writes out_dir/{samples.jsonl.gz, traces.npz, timing.json}; timing.json is the done marker."""
    rt = _runtime()
    out_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)
    done = out_dir / "timing.json"
    if done.exists() and not fresh:
        print(f"[{model_id}] done already, skipping", flush=True)
        return {**json.loads(done.read_text()), "skipped": True}
    t_start = time.time()
    tok, tinfo = rt.load_tokenizer(model_id)
    stops = stop_ids_for(rt, model_id, tok)
    prompt_ids = {r["row_idx"]: rt.encode_prompt(tok, rt.build_prompt(tok, r["problem"])) for r in rows}
    close_ids = rt.encode_prompt(tok, rt.THINK_CLOSE)
    cps = checkpoints(rounds)
    max_len = max(len(p) for p in prompt_ids.values()) + cps[-1] + 64
    max_len = int(math.ceil(max_len / 256.0) * 256)
    info = {"model_id": model_id, "K": K, "rounds": list(rounds), "trunc_caps": list(trunc_caps),
            "budget_s": budget_s, "stop_ids": stops, "max_model_len": max_len, **tinfo}
    print(f"[{model_id}] {len(rows)} rows x K={K}; stops {stops}; max_model_len {max_len}", flush=True)

    state_path = state_dir / "state.json.gz"
    state = None
    if state_path.exists() and not fresh:
        state = _load_json_gz(state_path)
        if state.get("K") != K or state.get("rounds") != list(rounds) or \
                sorted(s["row"] for s in state["seqs"] if s["k"] == 0) != sorted(prompt_ids):
            print(f"[{model_id}] state config mismatch; starting fresh", flush=True)
            state = None
    if state is None:
        state = {"K": K, "rounds": list(rounds), "round_done": 0, "round_log": [],
                 "seqs": [{"row": r["row_idx"], "k": k, "toks": [], "lps": [], "finished": False,
                           "forced": {}} for r in rows for k in range(K)]}

    llm = make_engine(model_id, max_len, info)
    if llm is None:
        return _hf_fallback(rt, model_id, rows, out_dir, budget_s, info, commit, t_start)

    from vllm import SamplingParams

    # canary: 2 prompts x 64 tokens, then a forced-answer parse
    t0 = time.time()
    can_rows = [r["row_idx"] for r in rows[:2]]
    can = llm.generate([{"prompt_token_ids": prompt_ids[i]} for i in can_rows],
                       SamplingParams(temperature=1.0, top_k=40, top_p=0.95, max_tokens=64, seed=BASE_SEED,
                                      logprobs=0, stop_token_ids=stops, detokenize=False,
                                      skip_special_tokens=False), use_tqdm=False)
    can_ids = [_out_ids_lps(o.outputs[0]) for o in can]
    if not all(len(ids) > 0 and all(math.isfinite(x) for x in lps) for ids, lps in can_ids):
        raise RuntimeError(f"{model_id}: canary produced empty output or non-finite logprobs")
    can_f = force_answers_vllm(llm, rt, tok, stops, [(prompt_ids[i], ids) for i, (ids, _) in zip(can_rows, can_ids)])
    info["canary"] = {"s": round(time.time() - t0, 1),
                      "text": [tok.decode(ids[:40], skip_special_tokens=False) for ids, _ in can_ids],
                      "forced": [f["answer"] for f in can_f]}
    print(f"[{model_id}] canary ok in {info['canary']['s']} s: {info['canary']['text'][0][:120]!r} forced={info['canary']['forced']}", flush=True)

    gen_s = sum(r["s"] for r in state["round_log"])
    budget_hit = False
    for rnd in range(state["round_done"], len(rounds)):
        r_len, cap = int(rounds[rnd]), cps[rnd]
        active = [s for s in state["seqs"] if not s["finished"] and not s.get("budget_stopped")]
        if not active:
            break
        if state["round_log"]:
            last = state["round_log"][-1]
            projected = 1.5 * r_len * last["s"] / max(1, last["round_tokens"])
            if gen_s + projected > budget_s:
                budget_hit = True
                print(f"[{model_id}] budget: {gen_s:.0f} s used + {projected:.0f} s projected > {budget_s:.0f} s; "
                      f"stopping before round {rnd} ({len(active)} active)", flush=True)
                for s in active:
                    s["budget_stopped"] = True
                break
        prompts = [{"prompt_token_ids": prompt_ids[s["row"]] + s["toks"]} for s in active]
        sps = [SamplingParams(temperature=1.0, top_k=40, top_p=0.95, max_tokens=r_len,
                              seed=sample_seed(s["row"], s["k"], rnd), logprobs=0, stop_token_ids=stops,
                              detokenize=False, skip_special_tokens=False) for s in active]
        t0 = time.time()
        outs = llm.generate(prompts, sps, use_tqdm=False)
        new_tok = 0
        for s, o in zip(active, outs):
            co = o.outputs[0]
            ids, lps = _out_ids_lps(co)
            fin = co.finish_reason == "stop"
            if fin:
                ids, lps = strip_stop(ids, lps, set(stops))
            new_tok += len(co.token_ids)
            s["toks"] += ids
            s["lps"] += [round(x, 4) if math.isfinite(x) else None for x in lps]
            s["finished"] = bool(fin)
        r_s = time.time() - t0
        gen_s += r_s
        # forced answers at this checkpoint for samples still unfinished at exactly `cap` tokens
        tf = time.time()
        need = [s for s in active if not s["finished"]] if cap in trunc_caps else []
        for s, f in zip(need, force_answers_vllm(llm, rt, tok, stops,
                                                 [(prompt_ids[s["row"]], s["toks"][:cap]) for s in need])):
            s["forced"][str(cap)] = f
        log = {"round": rnd, "cap": cap, "n_active": len(active), "new_tokens": new_tok,
               "round_tokens": r_len, "s": round(r_s, 1), "tok_s": round(new_tok / r_s, 1) if r_s else 0.0,
               "n_finished_total": sum(s["finished"] for s in state["seqs"]),
               "forced_n": len(need), "forced_s": round(time.time() - tf, 1)}
        state["round_log"].append(log)
        state["round_done"] = rnd + 1
        _save_json_gz(state_path, state)
        commit()
        print(f"[{model_id}] round {rnd} cap {cap}: {log}", flush=True)

    # forced "full" for every unfinished sample (cap reached or budget stop)
    tf = time.time()
    need = [s for s in state["seqs"] if not s["finished"] and FULL not in s["forced"]]
    for s, f in zip(need, force_answers_vllm(llm, rt, tok, stops, [(prompt_ids[s["row"]], s["toks"]) for s in need])):
        s["forced"][FULL] = f
        for c in trunc_caps:  # budget-stopped before reaching c: cap-c answer = forced at its length
            if str(c) not in s["forced"] and len(s["toks"]) < c:
                s["forced"][str(c)] = {**f, "from_len": len(s["toks"])}
    full_forced_s = time.time() - tf
    _save_json_gz(state_path, state)
    commit()
    del llm
    _cleanup()
    return _write_outputs(rt, tok, model_id, rows, prompt_ids, close_ids, state, out_dir, info, commit,
                          t_start, gen_s, full_forced_s, budget_hit, engine="vllm")


def _cleanup():
    import gc

    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def _write_outputs(rt, tok, model_id, rows, prompt_ids, close_ids, state, out_dir, info, commit,
                   t_start, gen_s, full_forced_s, budget_hit, engine):
    import numpy as np

    by_row = {r["row_idx"]: r for r in rows}
    recs, flat_ids, flat_lps, offsets = [], [], [], [0]
    for s in state["seqs"]:
        rec = summarize_sample(rt, tok, s, close_ids, prompt_ids[s["row"]])
        r = by_row[s["row"]]
        rec.update(model_id=model_id, problem_hash=r.get("problem_hash"), family_id=r.get("family_id"),
                   engine=engine)
        recs.append(rec)
        flat_ids += s["toks"]
        flat_lps += [float("nan") if v is None else v for v in s["lps"]]
        offsets.append(len(flat_ids))
    with gzip.open(out_dir / "samples.jsonl.gz", "wt", encoding="utf-8") as fh:
        for rec in recs:
            fh.write(json.dumps(rec) + "\n")
    np.savez_compressed(out_dir / "traces.npz", tok_ids=np.asarray(flat_ids, dtype=np.int32),
                        lps=np.asarray(flat_lps, dtype=np.float16), offsets=np.asarray(offsets, dtype=np.int64),
                        row_idx=np.asarray([s["row"] for s in state["seqs"]], dtype=np.int32),
                        k=np.asarray([s["k"] for s in state["seqs"]], dtype=np.int32))
    n_tok = [len(s["toks"]) for s in state["seqs"]]
    dup = 0
    for r in rows:
        seen = [tuple(s["toks"][:64]) for s in state["seqs"] if s["row"] == r["row_idx"]]
        dup += len(seen) - len(set(seen))
    timing = {**info, "engine": engine, "n_rows": len(rows), "n_samples": len(state["seqs"]),
              "gen_s": round(gen_s, 1), "full_forced_s": round(full_forced_s, 1),
              "total_s": round(time.time() - t_start, 1), "budget_hit": budget_hit,
              "new_tokens": int(sum(n_tok)), "tok_s_overall": round(sum(n_tok) / gen_s, 1) if gen_s else None,
              "tokens_mean": round(sum(n_tok) / len(n_tok), 1), "tokens_max": max(n_tok),
              "finished_frac": round(sum(s["finished"] for s in state["seqs"]) / len(state["seqs"]), 3),
              "none_frac_full": round(sum(rec["answers"][FULL] is None for rec in recs) / len(recs), 3),
              "duplicate_prefix64": dup, "round_log": state["round_log"]}
    (out_dir / "timing.json").write_text(json.dumps(timing, indent=1, default=str))
    commit()
    print(f"[{model_id}] wrote {out_dir}: gen {timing['gen_s']} s, {timing['new_tokens']} tokens, "
          f"{timing['tok_s_overall']} tok/s, finished {timing['finished_frac']}, None@full {timing['none_frac_full']}",
          flush=True)
    return timing


def _hf_fallback(rt, model_id, rows, out_dir, budget_s, info, commit, t_start):
    """vLLM could not load the model: HF `runtime.sample_capped`, K=4, cap 8k, under the budget."""
    print(f"[{model_id}] HF FALLBACK: K={HF_FALLBACK_K}, caps {HF_FALLBACK_CAPS}", flush=True)
    model, tok, minfo = rt.load_model(model_id, device="cuda")
    t0 = time.time()
    out = rt.sample_capped(model, tok, [r["problem"] for r in rows], K=HF_FALLBACK_K, caps=list(HF_FALLBACK_CAPS),
                           deadline_ts=time.time() + budget_s, seed=BASE_SEED, tail_conf=True)
    gen_s = time.time() - t0
    recs = []
    for i, r in enumerate(rows):
        for k in range(HF_FALLBACK_K):
            fin = out["finished"][i][k]
            rec = {"row_idx": r["row_idx"], "k": k, "n_tokens": out["n_tokens"][i][k], "finished": fin,
                   "budget_stopped": out["deadline_tripped"], "tail_conf": _finite(out["tail_conf"][i][k]),
                   "text_tail": out["texts_tail"][i][k], "model_id": model_id, "engine": "hf_fallback",
                   "problem_hash": r.get("problem_hash"), "family_id": r.get("family_id"),
                   "answers": {str(c): out["answers"][c][i][k] for c in HF_FALLBACK_CAPS},
                   "forced": {str(c): out["forced"][c][i][k] for c in HF_FALLBACK_CAPS}}
            recs.append(rec)
    with gzip.open(out_dir / "samples.jsonl.gz", "wt", encoding="utf-8") as fh:
        for rec in recs:
            fh.write(json.dumps(rec) + "\n")
    n_tok = [x for row in out["n_tokens"] for x in row]
    timing = {**info, **{k: v for k, v in minfo.items() if k != "stop_ids"}, "engine": "hf_fallback",
              "K": HF_FALLBACK_K, "caps": list(HF_FALLBACK_CAPS), "n_rows": len(rows), "n_samples": len(recs),
              "gen_s": round(gen_s, 1), "total_s": round(time.time() - t_start, 1),
              "new_tokens": out["new_tokens"], "tok_s_overall": out["tok_s"], "batch_size": out["batch_size"],
              "deadline_tripped": out["deadline_tripped"], "tokens_mean": round(sum(n_tok) / len(n_tok), 1)}
    (out_dir / "timing.json").write_text(json.dumps(timing, indent=1, default=str))
    commit()
    del model
    _cleanup()
    return timing


# --------------------------------------------------------------------------- HF timing (eval stack)

def hf_timing_model(model_id: str, problems: list[str], configs, deadline_s: float = 120.0) -> dict:
    """Load with runtime.load_model and time runtime.sample_capped at each (batch_size, cap).
    K per config = batch_size // len(problems); a deadline guard bounds each config."""
    import torch

    rt = _runtime()
    t0 = time.time()
    model, tok, info = rt.load_model(model_id, device="cuda")
    res = {"model_id": model_id, "class": info["class"], "loaded_by": info["loaded_by"], "load_s": info["load_s"],
           "gpu": torch.cuda.get_device_name(0), "configs": []}
    try:
        rt.sample_capped(model, tok, problems[:1], K=2, caps=[16], batch_size=2)  # canary / warm-up
        for bs, cap in configs:
            K = max(1, bs // len(problems))
            torch.cuda.reset_peak_memory_stats()
            t1 = time.time()
            try:
                o = rt.sample_capped(model, tok, problems, K=K, caps=[cap], batch_size=K * len(problems),
                                     deadline_ts=time.time() + deadline_s)
            except torch.cuda.OutOfMemoryError as exc:
                torch.cuda.empty_cache()
                res["configs"].append({"batch": K * len(problems), "cap": cap, "error": f"OOM: {str(exc)[:200]}"})
                continue
            n_tok = [x for row in o["n_tokens"] for x in row]
            rec = {"batch": K * len(problems), "K": K, "cap": cap, "gen_s": o["gen_s"], "new_tokens": o["new_tokens"],
                   "tok_s": o["tok_s"], "tok_s_per_seq": round(o["tok_s"] / (K * len(problems)), 2),
                   "deadline_tripped": o["deadline_tripped"], "mean_tokens": round(sum(n_tok) / len(n_tok), 1),
                   "finished_frac": round(sum(f for row in o["finished"] for f in row) / len(n_tok), 3),
                   "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                   "wall_s_incl_forced": round(time.time() - t1, 1)}
            res["configs"].append(rec)
            print(f"[{model_id}] HF timing {rec}", flush=True)
    finally:
        res["total_s"] = round(time.time() - t0, 1)
        del model
        _cleanup()
    return res
