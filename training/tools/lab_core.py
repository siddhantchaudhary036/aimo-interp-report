#!/usr/bin/env python3
"""Self-labelled lab sampling core (REC-S-015 lab-v1; prereg-sub2 §2.3-2.5). **Agent: Siddhant's agent**.

The per-model work of the Modal app `modal_lab.py`, kept here so the pure helpers are unit tested
on CPU (`SIDDHANT_WORK/tests/test_lab_core.py`). Top level is stdlib only; vLLM / torch are imported
inside the GPU functions. Engine, stop ids, raw-logprob extraction and the forced-answer construction
are reused from `oracle_core.py` (RUN-S-012); prompts, parsing and the forced-answer suffix come from
`SIDDHANT_WORK/v1/runtime.py`; E1 primitives from `SIDDHANT_WORK/v2/features_v2.py`.

Per (model, lab problem): label samples k = 0..9 for each condition orig / D / R with
max_tokens = 16,384, and feature samples k = 10..13 on orig with max_tokens = 4,096. Decoding T 1.0,
top_k 40, top_p 0.95, thinking on (model default), token ids into vLLM. Seed per request =
1234 + int(sha256(f"{lab_id}|{condition}|{k}")[:7], 16). One `llm.generate` per chunk of problems,
then one batched greedy forced-answer pass (at 16,384 for unfinished label samples, at 4,096 for
unfinished feature samples). One `chunk_<nn>.jsonl.gz` per chunk (header line + one line per sample),
committed to the Volume; existing chunks are skipped on restart; `timing.json` = done marker. Before
each chunk after the first of this run, the projected time (last chunk's seconds scaled by size) is
checked against the generation budget; problems not run are reported as missing, never imputed.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import sys
import time
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
CONDITIONS = ("orig", "D", "R")
TEXT_KEY = {"orig": "original", "D": "D", "R": "R"}
K_LABEL = 10
K_FEAT = 4
MAX_LABEL = 16384
MAX_FEAT = 4096
BASE_SEED = 1234
NONE_STOP_FRAC = 0.30  # pilot sanity: stop if > 30% of label samples have no final answer


def _paths():
    for p in (WORK / "v1", WORK / "v2", WORK / "tools"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def request_seed(lab_id: str, condition: str, k: int) -> int:
    return BASE_SEED + int(hashlib.sha256(f"{lab_id}|{condition}|{k}".encode()).hexdigest()[:7], 16)


def request_plan(problems: list[dict], k_label: int = K_LABEL, k_feat: int = K_FEAT,
                 max_label: int = MAX_LABEL, max_feat: int = MAX_FEAT) -> list[dict]:
    """All requests for a chunk, in a fixed order (problem, condition, k)."""
    out = []
    for p in problems:
        for c in CONDITIONS:
            for k in range(k_label):
                out.append({"lab_id": p["lab_id"], "cond": c, "k": k, "kind": "label", "max_tokens": max_label,
                            "seed": request_seed(p["lab_id"], c, k)})
        for k in range(k_label, k_label + k_feat):
            out.append({"lab_id": p["lab_id"], "cond": "orig", "k": k, "kind": "feature", "max_tokens": max_feat,
                        "seed": request_seed(p["lab_id"], "orig", k)})
    return out


def chunk_problems(problems: list[dict], size: int) -> list[list[dict]]:
    size = max(1, int(size))
    return [problems[i:i + size] for i in range(0, len(problems), size)]


def chunk_path(out_dir: Path, n: int) -> Path:
    return Path(out_dir) / f"chunk_{n:02d}.jsonl.gz"


def read_chunk(path: Path) -> tuple[dict, list[dict]]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        lines = [json.loads(l) for l in fh if l.strip()]
    return lines[0], lines[1:]


def write_chunk(path: Path, header: dict, samples: list[dict]) -> None:
    tmp = Path(str(path) + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        fh.write(json.dumps(header) + "\n")
        for s in samples:
            fh.write(json.dumps(s) + "\n")
    tmp.replace(path)


def existing_chunk_ok(path: Path, lab_ids: list[str]) -> bool:
    """True if the chunk file exists and covers exactly these lab_ids (resume); raises on a mismatch."""
    if not Path(path).exists():
        return False
    header, _ = read_chunk(path)
    if header.get("lab_ids") != list(lab_ids):
        raise RuntimeError(f"{path}: chunk holds {header.get('lab_ids')}, expected {lab_ids}")
    return True


def project_next_s(last_s: float, last_n: int, next_n: int) -> float:
    return float(last_s) * next_n / max(1, last_n)


def is_correct(answer, gold) -> bool:
    return answer is not None and not isinstance(answer, bool) and isinstance(answer, int) and answer == int(gold)


# --------------------------------------------------------------------------- GPU

def _force(llm, rt, tok, stops, items, max_new: int = 12) -> list[dict]:
    """items: (prompt_ids, gen_prefix_ids). Same construction as runtime.force_answers /
    oracle_core.force_answers_vllm, also returning the continuation text (forced-answer tail)."""
    import oracle_core as oc  # noqa: PLC0415
    from vllm import SamplingParams  # noqa: PLC0415

    if not items:
        return []
    prompts, texts = [], []
    for p, g in items:
        gt = tok.decode(list(g), skip_special_tokens=False)
        suf = rt.forced_answer_suffix(gt)
        prompts.append({"prompt_token_ids": list(p) + list(g) + rt.encode_prompt(tok, suf)})
        texts.append(gt + suf)
    sp = SamplingParams(temperature=0.0, max_tokens=max_new, logprobs=0, stop_token_ids=list(stops),
                        detokenize=False, skip_special_tokens=False)
    outs = llm.generate(prompts, sp, use_tqdm=False)
    res = []
    for t, o in zip(texts, outs):
        ids, lps = oc.strip_stop(*oc._out_ids_lps(o.outputs[0]), set(stops))
        cont = tok.decode(ids, skip_special_tokens=False)
        lc = rt._answer_logconf(tok, ids, lps)
        res.append({"answer": rt.parse_answer(t + cont), "logconf": lc if math.isfinite(lc) else None,
                    "cont": cont})
    return res


def run_lab(model_id: str, problems: list[dict], out_dir, budget_s: float, commit=lambda: None,
            chunk_size: int = 5, k_label: int = K_LABEL, k_feat: int = K_FEAT, max_label: int = MAX_LABEL,
            max_feat: int = MAX_FEAT, fresh: bool = False) -> dict:
    """problems: dicts with lab_id, gold, original, D, R. Returns the timing dict (also timing.json)."""
    _paths()
    import features_v2 as fv  # noqa: PLC0415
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
    t_start = time.time()
    tok, tinfo = rt.load_tokenizer(model_id)
    decode = lambda ids: tok.decode(list(ids), skip_special_tokens=False)  # noqa: E731
    stops = oc.stop_ids_for(rt, model_id, tok)
    close_ids = rt.encode_prompt(tok, rt.THINK_CLOSE)
    pids = {(p["lab_id"], c): rt.encode_prompt(tok, rt.build_prompt(tok, p[TEXT_KEY[c]]))
            for p in problems for c in CONDITIONS}
    max_len = int(math.ceil((max(len(v) for v in pids.values()) + max(max_label, max_feat) + 64) / 256.0) * 256)
    info = {"model_id": model_id, "k_label": k_label, "k_feat": k_feat, "max_label": max_label, "max_feat": max_feat,
            "budget_s": budget_s, "chunk_size": chunk_size, "stop_ids": stops, "max_model_len": max_len,
            "lab_ids": [p["lab_id"] for p in problems], **tinfo}
    print(f"[{model_id}] {len(problems)} problems; stops {stops}; max_model_len {max_len}", flush=True)
    llm = oc.make_engine(model_id, max_len, info)
    if llm is None:
        raise RuntimeError(f"{model_id}: vLLM engine failed: {info.get('engine_errors')}")

    # canary: 2 prompts x 64 tokens + forced-answer parse
    t0 = time.time()
    can_keys = [(problems[0]["lab_id"], "orig"), (problems[0]["lab_id"], "D")]
    can = llm.generate([{"prompt_token_ids": pids[k]} for k in can_keys],
                       SamplingParams(temperature=1.0, top_k=40, top_p=0.95, max_tokens=64, seed=BASE_SEED, logprobs=0,
                                      stop_token_ids=stops, detokenize=False, skip_special_tokens=False), use_tqdm=False)
    can_ids = [oc._out_ids_lps(o.outputs[0]) for o in can]
    if not all(len(i) > 0 and all(math.isfinite(x) for x in l) for i, l in can_ids):
        raise RuntimeError(f"{model_id}: canary produced empty output or non-finite logprobs")
    cf = _force(llm, rt, tok, stops, [(pids[k], i) for k, (i, _) in zip(can_keys, can_ids)])
    info["canary"] = {"s": round(time.time() - t0, 1), "text": decode(can_ids[0][0][:40]),
                      "forced": [f["answer"] for f in cf]}
    print(f"[{model_id}] canary ok: {info['canary']}", flush=True)

    chunks = chunk_problems(problems, chunk_size)
    chunk_log, gen_s, last = [], 0.0, None
    missing, budget_hit = [], False
    for n, ch in enumerate(chunks):
        ids_ch = [p["lab_id"] for p in ch]
        path = chunk_path(out_dir, n)
        if existing_chunk_ok(path, ids_ch):
            hdr, _ = read_chunk(path)
            chunk_log.append({**hdr, "resumed": True})
            print(f"[{model_id}] chunk {n} exists, skipping", flush=True)
            continue
        if last is not None:
            proj = project_next_s(last["gen_s"], last["n_problems"], len(ch))
            if gen_s + proj > budget_s:
                budget_hit = True
                missing = [p["lab_id"] for c2 in chunks[n:] for p in c2]
                print(f"[{model_id}] budget: {gen_s:.0f} s + {proj:.0f} s projected > {budget_s:.0f} s; "
                      f"not running {missing}", flush=True)
                break
        plan = request_plan(ch, k_label, k_feat, max_label, max_feat)
        gold = {p["lab_id"]: p["gold"] for p in ch}
        prompts = [{"prompt_token_ids": pids[(r["lab_id"], r["cond"])]} for r in plan]
        sps = [SamplingParams(temperature=1.0, top_k=40, top_p=0.95, max_tokens=r["max_tokens"], seed=r["seed"],
                              logprobs=0 if r["kind"] == "feature" else None, stop_token_ids=stops,
                              detokenize=False, skip_special_tokens=False) for r in plan]
        t0 = time.time()
        outs = llm.generate(prompts, sps, use_tqdm=False)
        g_s = time.time() - t0
        gen = []
        for r, o in zip(plan, outs):
            co = o.outputs[0]
            ids, lps = oc._out_ids_lps(co)
            fin = co.finish_reason == "stop"
            if fin:
                ids, lps = oc.strip_stop(ids, lps, set(stops))
            gen.append((r, ids, lps, fin, len(co.token_ids)))
        new_tok = sum(g[4] for g in gen)
        tf = time.time()
        need = [g for g in gen if not g[3]]
        forced = _force(llm, rt, tok, stops, [(pids[(g[0]["lab_id"], g[0]["cond"])], g[1][:g[0]["max_tokens"]])
                                             for g in need])
        fmap = {id(g): f for g, f in zip(need, forced)}
        f_s = time.time() - tf
        samples = []
        for g in gen:
            r, ids, lps, fin, _ = g
            text = decode(ids)
            nat = rt.parse_answer(text) if fin else None
            f = fmap.get(id(g))
            final = nat if fin else (f["answer"] if f else None)
            rec = {**r, "model_id": model_id, "n_tokens": len(ids), "finished": bool(fin),
                   "truncated": not fin, "answer_natural": nat,
                   "forced_answer": f["answer"] if f else None, "forced_logconf": f["logconf"] if f else None,
                   "forced_cont": f["cont"] if f else None, "answer_final": final,
                   "correct": is_correct(final, gold[r["lab_id"]]),
                   "n_wait": len(fv.WAIT_RE.findall(text)), "text_tail": text[-1500:]}
            if r["kind"] == "feature":
                rec["prims"] = fv.sample_primitives(ids, lps, fin, final, decode, close_ids,
                                                    forced_logconf=f["logconf"] if f else None, cap=max_feat)
                rec["tok_ids"] = ids
                rec["lps"] = [round(x, 4) if math.isfinite(x) else None for x in lps]
            samples.append(rec)
        lab_s = [s for s in samples if s["kind"] == "label"]
        hdr = {"chunk": n, "lab_ids": ids_ch, "model_id": model_id, "n_problems": len(ch), "n_requests": len(plan),
               "gen_s": round(g_s, 1), "forced_s": round(f_s, 1), "new_tokens": new_tok,
               "tok_s": round(new_tok / g_s, 1) if g_s else None, "n_forced": len(need),
               "label_trunc_frac": round(sum(s["truncated"] for s in lab_s) / len(lab_s), 4),
               "label_none_frac": round(sum(s["answer_final"] is None for s in lab_s) / len(lab_s), 4),
               "label_tokens_mean": round(sum(s["n_tokens"] for s in lab_s) / len(lab_s), 1)}
        write_chunk(path, hdr, samples)
        commit()
        gen_s += g_s + f_s
        last = hdr | {"gen_s": g_s + f_s}
        chunk_log.append(hdr)
        print(f"[{model_id}] chunk {n}: {hdr}", flush=True)
    del llm
    oc._cleanup()
    done_ids = [i for c in chunk_log for i in c["lab_ids"]]
    tot_tok = sum(c["new_tokens"] for c in chunk_log)
    tot_gen = sum(c["gen_s"] for c in chunk_log)
    nreq = sum(c["n_requests"] for c in chunk_log)
    lab_n = sum(c["n_problems"] * len(CONDITIONS) * k_label for c in chunk_log)
    timing = {**info, "engine": "vllm", "chunks": chunk_log, "lab_ids_done": done_ids, "lab_ids_missing": missing,
              "budget_hit": budget_hit, "gen_s": round(tot_gen, 1), "total_s": round(time.time() - t_start, 1),
              "new_tokens": tot_tok, "tok_s_overall": round(tot_tok / tot_gen, 1) if tot_gen else None,
              "n_requests": nreq,
              "label_trunc_frac": round(sum(c["label_trunc_frac"] * c["n_problems"] for c in chunk_log)
                                        / max(1, sum(c["n_problems"] for c in chunk_log)), 4),
              "label_none_frac": round(sum(c["label_none_frac"] * c["n_problems"] for c in chunk_log)
                                       / max(1, sum(c["n_problems"] for c in chunk_log)), 4),
              "n_label_samples": lab_n}
    timing["pilot_sanity_ok"] = timing["label_none_frac"] <= NONE_STOP_FRAC
    (out_dir / "timing.json").write_text(json.dumps(timing, indent=1, default=str))
    commit()
    print(f"[{model_id}] done: {json.dumps({k: timing[k] for k in ('gen_s', 'total_s', 'new_tokens', 'tok_s_overall', 'label_trunc_frac', 'label_none_frac', 'lab_ids_missing')})}", flush=True)
    return timing


def prefill_lab(models: list[str], problems: list[dict], out_dir, commit=lambda: None) -> dict:
    """B1- input: runtime.prefill_features min20 on every lab original, per model (eval image)."""
    _paths()
    import runtime as rt  # noqa: PLC0415

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {}
    for m in models:
        path = out_dir / f"{rt.safe_id(m)}.json"
        if path.exists():
            res[m] = json.loads(path.read_text())
            continue
        t0 = time.time()
        model, tok, minfo = rt.load_model(m, device="cuda")
        out = rt.prefill_features(model, tok, [p["original"] for p in problems], nocot=False, keep_states=False)
        rec = {"model_id": m, "load_s": minfo["load_s"], "s": round(time.time() - t0, 1),
               "min20": {p["lab_id"]: float(v) for p, v in zip(problems, out["min20"])}}
        path.write_text(json.dumps(rec))
        commit()
        res[m] = rec
        model = None
        rt.free_model(model)
        print(f"[{m}] prefill {len(problems)} in {rec['s']} s", flush=True)
    return {m: {"n": len(r["min20"]), "s": r.get("s")} for m, r in res.items()}
