"""Modal app `aimo-judge-v1`: LLM-judge narrow features over stored E1 traces (REC-S-064, preregistration-judge.md).

**Agent: Siddhant's agent.** One A100-80GB container, vLLM 0.31.0 (same image recipe as `modal_cc.py`), judge
Qwen/Qwen3.5-4B with thinking off. Inputs come from `data/judge-v1/items.jsonl.gz` (built locally by
`judge_prep.py`, label-free), baked into the image. Each request is one frozen question after a shared prefix
(problem + trace(s)); `max_tokens=1`, `logprobs=20`, P(yes) read from the next-token distribution. Requests are
issued group-first so prefix caching reuses the trace prefill for the other questions.

The container writes `/out/judge_v1/<run_id>/answers.json` after every chunk and commits, so a crash keeps
what is done and a rerun skips it. Only one function is spawned (a detached app keeps the last triggered one).

  modal run --detach SIDDHANT_WORK/tools/modal_judge.py --run-id RUN-S-071
  modal app list ; modal app logs <app-id>
  modal volume get --force aimo-features /judge_v1/RUN-S-071 SIDDHANT_WORK/data/modal/
"""
from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path

import modal

TOOLS = Path(__file__).resolve().parent
WORK = TOOLS.parent
HF_CACHE, OUT = "/hf-cache", "/out"
GPU = "A100-80GB"
VLLM_VERSION = "0.31.0"
JUDGE = "Qwen/Qwen3.5-4B"
TIMEOUT_S = 60 * 60
BUDGET_S = 40 * 60          # generation budget; the rest is engine start and writes
CHUNK_ITEMS = 16            # Qwen3.5-4B: 16 cases' prefixes fit the prefix cache on A100-80GB
GPT_OSS = "openai/gpt-oss-120b"
CHUNK_ITEMS_GPT_OSS = 4     # ~7 GB of KV left beside 62 GiB of weights on H100: keep each chunk's prefixes cached
ITEMS = WORK / "data" / "judge-v1" / "items.jsonl.gz"
_ENV = {"HF_HOME": HF_CACHE, "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
        "VLLM_USE_FLASHINFER_SAMPLER": "0"}

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(f"vllm=={VLLM_VERSION}", "transformers==5.13.0", "numpy")
    .env(_ENV)
    .add_local_dir(str(WORK / "v1"), "/root/work/v1", ignore=["__pycache__", "*.pyc"])
    .add_local_file(str(WORK / "v2" / "features_v2.py"), "/root/work/v2/features_v2.py")
    .add_local_file(str(TOOLS / "oracle_core.py"), "/root/work/tools/oracle_core.py")
    .add_local_file(str(WORK / "judge" / "judge_v1.py"), "/root/work/judge/judge_v1.py")
    .add_local_file(str(ITEMS), "/root/work/data/items.jsonl.gz")
)
hf_vol = modal.Volume.from_name("aimo-hf-cache")
out_vol = modal.Volume.from_name("aimo-features", create_if_missing=True)
app = modal.App("aimo-judge-v1")


def build_requests(items: list[dict], jv, render, encode) -> list[dict]:
    """One request per (case, question[, sample]). `group` = shared prefix; `first` marks the request that
    warms the prefix cache for its group."""
    reqs = []
    for it in items:
        px = jv.user_prefix_cross(it["problem"], it["traces"])
        for j, (qid, _, q) in enumerate(jv.CROSS):
            reqs.append({"key": it["key"], "qid": qid, "k": None, "group": f"{it['key']}|x", "first": j == 0,
                         "ids": encode(render(jv.with_question(px, q)))})
        for k, t in enumerate(it["traces"]):
            ps = jv.user_prefix_single(it["problem"], t)
            for j, (qid, _, q) in enumerate(jv.PER_SAMPLE):
                reqs.append({"key": it["key"], "qid": qid, "k": k, "group": f"{it['key']}|{k}", "first": j == 0,
                             "ids": encode(render(jv.with_question(ps, q)))})
    return reqs


def render_for(judge_model: str, tok, jv):
    """Chat rendering that leaves the next token = the answer word.
    Qwen3.5: thinking off plus an empty think block. gpt-oss (harmony): low effort and the assistant turn
    opened on the final channel, skipping the analysis channel."""
    def render(user: str) -> str:
        msgs = [{"role": "system", "content": jv.SYSTEM}, {"role": "user", "content": user}]
        if "gpt-oss" in judge_model:
            r = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="low")
            return r + "<|channel|>final<|message|>"
        try:
            r = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            r = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return jv.close_thinking(r)
    return render


@app.function(image=vllm_image, cpu=4, memory=8192, timeout=40 * 60, volumes={HF_CACHE: hf_vol})
def fetch_weights(repo_id: str) -> dict:
    """Download a public checkpoint into the aimo-hf-cache Volume (top-level safetensors only)."""
    import os
    os.environ["HF_HUB_OFFLINE"] = "0"  # the image is offline by default; this container must reach the Hub
    from huggingface_hub import snapshot_download

    t0 = time.time()
    path = snapshot_download(repo_id, cache_dir=os.path.join(HF_CACHE, "hub"),
                             ignore_patterns=["original/*", "metal/*", "*.pth", "*.bin"])
    size = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
    hf_vol.commit()
    return {"repo": repo_id, "path": path, "gib": round(size / 2**30, 1), "s": round(time.time() - t0, 1)}


def _judge_impl(run_id: str, judge_model: str, budget_s: int, chunk_items: int) -> dict:
    sys.path[:0] = ["/root/work/v1", "/root/work/v2", "/root/work/judge", "/root/work/tools"]
    import judge_v1 as jv
    import oracle_core as oc
    import runtime as rt
    from vllm import SamplingParams

    t_start = time.time()
    out_dir = Path(OUT) / "judge_v1" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    ans_path = out_dir / "answers.json"
    done = json.loads(ans_path.read_text()) if ans_path.exists() else {}

    with gzip.open("/root/work/data/items.jsonl.gz", "rt", encoding="utf-8") as fh:
        items = [json.loads(l) for l in fh if l.strip()]
    items.sort(key=lambda it: (it["src"] != "train", it["key"]))  # train first: smallest and always wanted
    tok, tinfo = rt.load_tokenizer(judge_model)
    yes_ids, no_ids = jv.answer_token_ids(lambda s: tok.encode(s, add_special_tokens=False))
    render = render_for(judge_model, tok, jv)

    t0 = time.time()
    reqs = build_requests(items, jv, render, lambda s: rt.encode_prompt(tok, s))
    n_tok = sum(len(r["ids"]) for r in reqs)
    max_len = int(-(-(max(len(r["ids"]) for r in reqs) + 16) // 256) * 256)
    info = {"run_id": run_id, "judge": judge_model, "version": jv.VERSION, "n_items": len(items),
            "n_requests": len(reqs), "prompt_tokens": n_tok, "max_model_len": max_len,
            "tokenize_s": round(time.time() - t0, 1), "yes_ids": sorted(yes_ids), "no_ids": sorted(no_ids), **tinfo}
    print(f"[judge] {json.dumps(info)}", flush=True)
    llm = oc.make_engine(judge_model, max_len, info)
    if llm is None:
        raise RuntimeError(f"no vLLM engine: {info.get('engine_errors')}")
    sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20, detokenize=False, skip_special_tokens=False)

    def run(batch: list[dict]) -> None:
        outs = llm.generate([{"prompt_token_ids": r["ids"]} for r in batch], sp, use_tqdm=False)
        for r, o in zip(batch, outs):
            lp = o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}
            top = {int(t): float(v.logprob) for t, v in lp.items()}
            p, mass = jv.p_yes(top, yes_ids, no_ids)
            arg = max(top, key=top.get) if top else None
            done[f"{r['key']}|{r['qid']}|{'' if r['k'] is None else r['k']}"] = {
                "p_yes": p, "mass": round(mass, 4), "argmax": arg}

    # canary: the first cross and first per-sample request, alone, with the rendered tail printed
    can = [reqs[0], next(r for r in reqs if r["k"] is not None)]
    t1 = time.time()
    run(can)
    info["canary"] = {"s": round(time.time() - t1, 1),
                      "tail": [tok.decode(r["ids"][-24:], skip_special_tokens=False) for r in can],
                      "answers": [done[f"{r['key']}|{r['qid']}|{'' if r['k'] is None else r['k']}"] for r in can],
                      "argmax_text": [tok.decode([done[f"{r['key']}|{r['qid']}|{'' if r['k'] is None else r['k']}"]
                                                  ["argmax"]]) for r in can]}
    print(f"[judge] canary {json.dumps(info['canary'], default=str)}", flush=True)
    if all(a["mass"] < 0.2 for a in info["canary"]["answers"]):
        info["error"] = "canary: judge puts < 20% mass on Yes/No"
        (out_dir / "info.json").write_text(json.dumps(info, indent=1, default=str))
        out_vol.commit()
        raise RuntimeError(info["error"])

    keys = [it["key"] for it in items]
    chunks, t_gen, n_done_tok = [], time.time(), 0
    for c0 in range(0, len(keys), chunk_items):
        if time.time() - t_gen > budget_s:
            info["budget_stopped_at_item"] = c0
            print(f"[judge] budget stop at item {c0}/{len(keys)}", flush=True)
            break
        ck = set(keys[c0:c0 + chunk_items])
        todo = [r for r in reqs if r["key"] in ck and
                f"{r['key']}|{r['qid']}|{'' if r['k'] is None else r['k']}" not in done]
        tc = time.time()
        run([r for r in todo if r["first"]])   # warm each group's prefix
        run([r for r in todo if not r["first"]])
        dt = time.time() - tc
        ctok = sum(len(r["ids"]) for r in todo)
        n_done_tok += ctok
        chunks.append({"items": f"{c0}-{c0 + len(ck)}", "requests": len(todo), "prompt_tokens": ctok,
                       "s": round(dt, 1), "tok_s_nominal": round(ctok / max(dt, 1e-6))})
        ans_path.write_text(json.dumps(done))
        out_vol.commit()
        print(f"[judge] chunk {chunks[-1]}", flush=True)
    info.update(chunks=chunks, gen_s=round(time.time() - t_gen, 1), total_s=round(time.time() - t_start, 1),
                n_answers=len(done), mass_lt_0_5=sum(v["mass"] < 0.5 for v in done.values()),
                p_none=sum(v["p_yes"] is None for v in done.values()))
    (out_dir / "info.json").write_text(json.dumps(info, indent=1, default=str))
    out_vol.commit()
    print(f"[judge] done {json.dumps({k: info[k] for k in ('gen_s', 'total_s', 'n_answers', 'mass_lt_0_5', 'p_none')})}",
          flush=True)
    return {k: v for k, v in info.items() if k not in ("chunks",)}


@app.function(image=vllm_image, gpu=GPU, cpu=8, memory=32768, timeout=TIMEOUT_S,
              volumes={HF_CACHE: hf_vol, OUT: out_vol})
def judge(run_id: str, judge_model: str = JUDGE, budget_s: int = BUDGET_S) -> dict:
    return _judge_impl(run_id, judge_model, budget_s, CHUNK_ITEMS)


@app.function(image=vllm_image, gpu="H100", cpu=8, memory=65536, timeout=TIMEOUT_S,
              volumes={HF_CACHE: hf_vol, OUT: out_vol})
def judge_h100(run_id: str, judge_model: str = GPT_OSS, budget_s: int = BUDGET_S) -> dict:
    return _judge_impl(run_id, judge_model, budget_s, CHUNK_ITEMS_GPT_OSS)


@app.function(image=vllm_image, cpu=1, memory=2048, timeout=TIMEOUT_S + 45 * 60, volumes={OUT: out_vol})
def driver_gpt_oss(run_id: str) -> dict:
    """One spawned driver: fetch gpt-oss into the cache (CPU), then judge on H100."""
    fetched = fetch_weights.remote(GPT_OSS)
    print(f"[driver] fetched {json.dumps(fetched)}", flush=True)
    res = judge_h100.remote(run_id, GPT_OSS)
    return {"fetched": fetched, "judge": res}


def _check_ledger(run_id: str) -> None:
    ledger = WORK / "compute_ledger.jsonl"
    rows = [json.loads(l) for l in ledger.read_text(encoding="utf-8").splitlines() if l.strip()] \
        if ledger.exists() else []
    hit = [r for r in rows if r.get("run_id") == run_id]
    if not hit or hit[-1].get("actual_dollars") is not None:
        raise SystemExit(f"refusing to launch: no open ledger estimate for {run_id}")


@app.local_entrypoint()
def main(run_id: str, judge_model: str = JUDGE):
    _check_ledger(run_id)
    h = driver_gpt_oss.spawn(run_id) if judge_model == GPT_OSS else judge.spawn(run_id, judge_model)
    out = WORK / "data" / "modal" / run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "spawned.json").write_text(json.dumps({"run_id": run_id, "app": "aimo-judge-v1", "gpu": GPU,
                                                  "judge": judge_model, "call_id": h.object_id}, indent=1),
                                      encoding="utf-8")
    print(f"spawned judge {h.object_id}; results at judge_v1/{run_id}/answers.json")
