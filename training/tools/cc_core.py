"""Correctness-corpus sampling core `cc-v1` (small-v4 plan Phase 1; REC-S-059). **Agent: Siddhant's agent**.

The per-model work of the Modal app `modal_cc.py`. Top level is stdlib only; vLLM is imported inside
`run_cc`. Pure helpers (`cc_seed`, `request_plan`, `shard`, `needs_force`, `make_record`) are unit
tested on CPU (`SIDDHANT_WORK/tests/test_cc_core.py`). Engine, stop ids, raw log-prob extraction and the
forced-answer construction are reused from `oracle_core.py` / `lab_core.py`; prompts, parsing and the
forced-answer suffix come from `runtime.py`; E1 primitives from `features_v2.py`.

Per (model, problem): K samples of the ORIGINAL problem at the label decoding (T 1.0, top_k 40,
top_p 0.95, thinking on), max_tokens CAP = 16,384, token ids into vLLM, sampled-token log-probs kept.
Seed per request = 4321 + int(sha256(f"{cc_id}|{k}")[:7], 16). After generation, one greedy
forced-answer pass per cap c in FORCE_CAPS for every sample that did not finish within c (prefix =
the first c generated tokens). Per sample: answers and gold correctness at every cap, forced
log-confidence, wait counts at every cap, the E1 primitives at 4,096 (features_v2.sample_primitives)
and the first KEEP generated token ids + log-probs (for teacher-forced hidden states later).
Outputs: <out_dir>/chunk_NN.jsonl.gz (header + one line per sample) and timing.json (done marker).
Resumable: existing chunks are skipped; a generation budget stops before a chunk that would not fit.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
K = 4
CAP = 16384
FORCE_CAPS = (1024, 2048, 4096, 16384)
FEAT_CAP = 4096
KEEP = 4096
BASE_SEED = 4321


def _paths():
    for p in (WORK / "v1", WORK / "v2", WORK / "tools"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


# --------------------------------------------------------------------------- pure helpers

def cc_seed(cc_id: str, k: int) -> int:
    return BASE_SEED + int(hashlib.sha256(f"{cc_id}|{k}".encode()).hexdigest()[:7], 16)


def request_plan(problems: list[dict], k: int = K, cap: int = CAP) -> list[dict]:
    """All requests for a chunk in a fixed order (problem, k)."""
    return [{"cc_id": p["cc_id"], "k": j, "max_tokens": int(cap), "seed": cc_seed(p["cc_id"], j)}
            for p in problems for j in range(int(k))]


def shard(problems: list[dict], n_shards: int, i: int) -> list[dict]:
    """Round-robin shard i of n (keeps every shard's source mix similar)."""
    return [p for j, p in enumerate(problems) if j % max(1, int(n_shards)) == int(i)]


def needs_force(n_tokens: int, finished: bool, c: int) -> bool:
    """A sample needs a forced answer at cap c unless it finished naturally within c tokens."""
    return not (bool(finished) and int(n_tokens) <= int(c))


def is_correct(answer, gold) -> bool:
    return answer is not None and not isinstance(answer, bool) and isinstance(answer, int) and answer == int(gold)


# --------------------------------------------------------------------------- launch plan (pure; used by modal_cc)

MODELS = (
    "Qwen/Qwen3.5-4B",
    "Skywork/Skywork-OR1-Math-7B",
    "allenai/Olmo-3-7B-Think",
    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
)
SMOKE_N = 8
# Shards per model for the full phase (Olmo / DeepSeek are 3-4x slower per token in lab-v1).
SHARDS = {"Qwen/Qwen3.5-4B": 2, "Skywork/Skywork-OR1-Math-7B": 1, "allenai/Olmo-3-7B-Think": 4,
          "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B": 3}
BUDGET_S = 75 * 60          # generation budget per full-phase container
SMOKE_BUDGET_S = 40 * 60
POOL = WORK / "data" / "cc-v1" / "problems.jsonl"


def sid(model_id: str) -> str:
    return model_id.replace("/", "__")


def load_pool(path: Path = POOL) -> list[dict]:
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    return [{"cc_id": r["cc_id"], "gold": r["gold"], "problem": r["problem"], "source": r["source"]} for r in rows]


def smoke_ids(pool: list[dict], n: int = SMOKE_N) -> list[str]:
    """Stratified: round-robin over sources in pool order until n problems."""
    by_src: dict = {}
    for p in pool:
        by_src.setdefault(p["source"], []).append(p["cc_id"])
    out, i = [], 0
    while len(out) < n and any(i < len(v) for v in by_src.values()):
        for v in by_src.values():
            if i < len(v) and len(out) < n:
                out.append(v[i])
        i += 1
    return out


HELDOUT_POOL = WORK / "data" / "heldout-meghna" / "problems.jsonl"
DEV_POOL = WORK / "data" / "dev-meghna" / "problems.jsonl"
HELDOUT_MODELS = ("Qwen/Qwen3.5-4B", "Skywork/Skywork-OR1-Math-7B", "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B")
HELDOUT_CAP = 4096          # = the bundle's E1 cap: features exactly as small-v3-1 / small-v4 compute them
HELDOUT_BUDGET_S = 40 * 60


def plan_calls(phase: str, models, pool: list[dict] | None = None) -> list[tuple]:
    """(model_id, problems, subdir under /cc_v1, budget_s, cap) per container.
    phase "heldout": Meghna's 26 frozen clean-lab problems x the 3 labelled models at cap 4,096 (v4
    confirmation, REC-S-061); used once, never to fit anything that ships."""
    if phase == "heldout":
        pool = load_pool(HELDOUT_POOL) if pool is None else pool
        return [(m, pool, f"heldout/{sid(m)}", HELDOUT_BUDGET_S, HELDOUT_CAP) for m in models if m in HELDOUT_MODELS]
    if phase == "dev":  # Meghna's 60 leaked development problems: indicator comparison only (small-v5, REC-S-063)
        pool = load_pool(DEV_POOL) if pool is None else pool
        return [(m, pool, f"dev/{sid(m)}", HELDOUT_BUDGET_S, HELDOUT_CAP) for m in models if m in HELDOUT_MODELS]
    pool = load_pool() if pool is None else pool
    sm = set(smoke_ids(pool))
    calls = []
    for m in models:
        if phase == "smoke":
            calls.append((m, [p for p in pool if p["cc_id"] in sm], f"smoke/{sid(m)}", SMOKE_BUDGET_S, CAP))
        else:
            rest = [p for p in pool if p["cc_id"] not in sm]
            for i in range(SHARDS[m]):
                calls.append((m, shard(rest, SHARDS[m], i), f"full/{sid(m)}/shard_{i}", BUDGET_S, CAP))
    return calls


def make_record(req: dict, model_id: str, ids: list, lps: list, finished: bool, gold, forced: dict,
                decode, close_ids, parse_answer, wait_re, sample_primitives,
                caps=FORCE_CAPS, feat_cap: int = FEAT_CAP, keep: int = KEEP) -> dict:
    """One sample's record. forced: {cap: {"answer", "logconf"} or None} for the caps needing force."""
    n = len(ids)
    text = decode(ids)
    nat = parse_answer(text) if finished else None
    ans_at, lc_at, corr_at, wait_at = {}, {}, {}, {}
    for c in caps:
        if needs_force(n, finished, c):
            f = forced.get(c) or {}
            ans_at[str(c)] = f.get("answer")
            lc_at[str(c)] = f.get("logconf")
        else:
            ans_at[str(c)] = nat
        corr_at[str(c)] = is_correct(ans_at[str(c)], gold)
        wait_at[str(c)] = len(wait_re.findall(decode(ids[:c]))) if n > c else len(wait_re.findall(text))
    top = str(max(caps))
    fin_feat = bool(finished) and n <= feat_cap
    prims = sample_primitives(ids, lps, finished, ans_at[str(feat_cap)], decode, close_ids,
                              forced_logconf=None if fin_feat else lc_at.get(str(feat_cap)), cap=feat_cap)
    return {**req, "model_id": model_id, "gold": int(gold), "n_tokens": n, "finished": bool(finished),
            "answer_natural": nat, "ans_at": ans_at, "logconf_at": lc_at, "correct_at": corr_at,
            "answer_final": ans_at[top], "correct": corr_at[top], "n_wait_at": wait_at, "prims4096": prims,
            "tok_ids": [int(t) for t in ids[:keep]],
            "lps": [round(float(x), 4) if x is not None and math.isfinite(float(x)) else None for x in lps[:keep]],
            "text_tail": text[-1500:]}


# --------------------------------------------------------------------------- GPU

def run_cc(model_id: str, problems: list[dict], out_dir, budget_s: float, commit=lambda: None,
           chunk_size: int = 32, k: int = K, cap: int = CAP, caps=FORCE_CAPS, fresh: bool = False) -> dict:
    """problems: dicts with cc_id, gold, problem. Returns the timing dict (also timing.json)."""
    _paths()
    import features_v2 as fv  # noqa: PLC0415
    import lab_core as lc  # noqa: PLC0415
    import oracle_core as oc  # noqa: PLC0415
    import runtime as rt  # noqa: PLC0415
    from vllm import SamplingParams  # noqa: PLC0415

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    done = out_dir / "timing.json"
    if done.exists() and not fresh:
        print(f"[{model_id}] done already, skipping", flush=True)
        return {**json.loads(done.read_text()), "skipped": True}
    if fresh:
        for f in out_dir.glob("chunk_*.jsonl.gz"):
            f.unlink()
    caps = tuple(sorted({int(c) for c in caps if int(c) <= int(cap)} | {int(cap)}))
    t_start = time.time()
    tok, tinfo = rt.load_tokenizer(model_id)
    decode = lambda ids: tok.decode(list(ids), skip_special_tokens=False)  # noqa: E731
    stops = oc.stop_ids_for(rt, model_id, tok)
    close_ids = rt.encode_prompt(tok, rt.THINK_CLOSE)
    pids = {p["cc_id"]: rt.encode_prompt(tok, rt.build_prompt(tok, p["problem"])) for p in problems}
    max_len = int(math.ceil((max(len(v) for v in pids.values()) + cap + 64) / 256.0) * 256)
    info = {"model_id": model_id, "K": k, "cap": cap, "force_caps": list(caps), "budget_s": budget_s,
            "chunk_size": chunk_size, "stop_ids": stops, "max_model_len": max_len,
            "cc_ids": [p["cc_id"] for p in problems], **tinfo}
    print(f"[{model_id}] {len(problems)} problems x K={k}; stops {stops}; max_model_len {max_len}", flush=True)
    llm = oc.make_engine(model_id, max_len, info)
    if llm is None:
        raise RuntimeError(f"{model_id}: vLLM engine failed: {info.get('engine_errors')}")

    t0 = time.time()
    first = problems[0]["cc_id"]
    can = llm.generate([{"prompt_token_ids": pids[first]}],
                       SamplingParams(temperature=1.0, top_k=40, top_p=0.95, max_tokens=64, seed=BASE_SEED,
                                      logprobs=0, stop_token_ids=stops, detokenize=False, skip_special_tokens=False),
                       use_tqdm=False)
    cid, clp = oc._out_ids_lps(can[0].outputs[0])
    if not cid or not all(math.isfinite(x) for x in clp):
        raise RuntimeError(f"{model_id}: canary produced empty output or non-finite logprobs")
    cf = lc._force(llm, rt, tok, stops, [(pids[first], cid)])
    info["canary"] = {"s": round(time.time() - t0, 1), "text": decode(cid[:40]), "forced": [f["answer"] for f in cf]}
    print(f"[{model_id}] canary ok: {info['canary']}", flush=True)

    chunks = lc.chunk_problems(problems, chunk_size)
    chunk_log, gen_s, last, missing, budget_hit = [], 0.0, None, [], False
    for n, ch in enumerate(chunks):
        ids_ch = [p["cc_id"] for p in ch]
        path = lc.chunk_path(out_dir, n)
        if path.exists():
            hdr, _ = lc.read_chunk(path)
            if hdr.get("cc_ids") != ids_ch:
                raise RuntimeError(f"{path}: chunk holds {hdr.get('cc_ids')}, expected {ids_ch}")
            chunk_log.append({**hdr, "resumed": True})
            print(f"[{model_id}] chunk {n} exists, skipping", flush=True)
            continue
        if last is not None:
            proj = lc.project_next_s(last["gen_s"], last["n_problems"], len(ch))
            if gen_s + proj > budget_s:
                budget_hit = True
                missing = [p["cc_id"] for c2 in chunks[n:] for p in c2]
                print(f"[{model_id}] budget: {gen_s:.0f} s + {proj:.0f} s projected > {budget_s:.0f} s; "
                      f"not running {len(missing)} problems", flush=True)
                break
        plan = request_plan(ch, k, cap)
        gold = {p["cc_id"]: p["gold"] for p in ch}
        sps = [SamplingParams(temperature=1.0, top_k=40, top_p=0.95, max_tokens=r["max_tokens"], seed=r["seed"],
                              logprobs=0, stop_token_ids=stops, detokenize=False, skip_special_tokens=False)
               for r in plan]
        t0 = time.time()
        outs = llm.generate([{"prompt_token_ids": pids[r["cc_id"]]} for r in plan], sps, use_tqdm=False)
        g_s = time.time() - t0
        gen = []
        for r, o in zip(plan, outs):
            co = o.outputs[0]
            ids, lps = oc._out_ids_lps(co)
            fin = co.finish_reason == "stop"
            if fin:
                ids, lps = oc.strip_stop(ids, lps, set(stops))
            gen.append((r, ids, lps, fin, len(co.token_ids)))
        tf = time.time()
        forced = {j: {} for j in range(len(gen))}
        n_forced = 0
        for c in caps:
            need = [j for j, g in enumerate(gen) if needs_force(len(g[1]), g[3], c)]
            res = lc._force(llm, rt, tok, stops, [(pids[gen[j][0]["cc_id"]], gen[j][1][:c]) for j in need])
            for j, f in zip(need, res):
                forced[j][c] = f
            n_forced += len(need)
        f_s = time.time() - tf
        samples = [make_record(g[0], model_id, g[1], g[2], g[3], gold[g[0]["cc_id"]], forced[j], decode, close_ids,
                               rt.parse_answer, fv.WAIT_RE, fv.sample_primitives, caps=caps)
                   for j, g in enumerate(gen)]
        new_tok = sum(g[4] for g in gen)
        hdr = {"chunk": n, "cc_ids": ids_ch, "model_id": model_id, "n_problems": len(ch), "n_requests": len(plan),
               "gen_s": round(g_s, 1), "forced_s": round(f_s, 1), "new_tokens": new_tok,
               "tok_s": round(new_tok / g_s, 1) if g_s else None, "n_forced": n_forced,
               "trunc_frac": round(sum(not s["finished"] for s in samples) / len(samples), 4),
               "tokens_mean": round(sum(s["n_tokens"] for s in samples) / len(samples), 1),
               "acc_final": round(sum(s["correct"] for s in samples) / len(samples), 4),
               "acc_4096": round(sum(s["correct_at"]["4096"] for s in samples) / len(samples), 4)}
        lc.write_chunk(path, hdr, samples)
        commit()
        gen_s += g_s + f_s
        last = hdr | {"gen_s": g_s + f_s}
        chunk_log.append(hdr)
        print(f"[{model_id}] chunk {n}: {json.dumps({k2: hdr[k2] for k2 in hdr if k2 != 'cc_ids'})}", flush=True)
    del llm
    oc._cleanup()
    tot_tok = sum(c["new_tokens"] for c in chunk_log)
    tot_gen = sum(c["gen_s"] for c in chunk_log)
    nprob = max(1, sum(c["n_problems"] for c in chunk_log))
    timing = {**info, "engine": "vllm", "chunks": chunk_log,
              "cc_ids_done": [i for c in chunk_log for i in c["cc_ids"]], "cc_ids_missing": missing,
              "budget_hit": budget_hit, "gen_s": round(tot_gen, 1), "total_s": round(time.time() - t_start, 1),
              "new_tokens": tot_tok, "tok_s_overall": round(tot_tok / tot_gen, 1) if tot_gen else None,
              "tokens_per_sample": round(tot_tok / max(1, sum(c["n_requests"] for c in chunk_log)), 1),
              "trunc_frac": round(sum(c["trunc_frac"] * c["n_problems"] for c in chunk_log) / nprob, 4),
              "acc_final": round(sum(c["acc_final"] * c["n_problems"] for c in chunk_log) / nprob, 4)}
    (out_dir / "timing.json").write_text(json.dumps(timing, indent=1, default=str))
    commit()
    print(f"[{model_id}] done: {json.dumps({k2: timing[k2] for k2 in ('gen_s', 'total_s', 'new_tokens', 'tok_s_overall', 'tokens_per_sample', 'trunc_frac', 'acc_final')})}", flush=True)
    return timing
