"""Modal app `aimo-judge-v2` (G1, report): LLM judges on the clean lab plus positive / difficulty controls.
**Agent: Siddhant's agent** (2026-11-03). Same engine, prompts, P(yes) scoring and spawn pattern as
tools/modal_judge.py (RUN-S-071/-072); only the request set differs (judge_v2.py). One spawned CPU driver runs
both judges in sequence (Qwen3.5-4B on A100, then gpt-oss-120b on H100) so a detached app keeps everything alive.

  $env:PYTHONIOENCODING='utf-8'; modal run --detach SIDDHANT_WORK/writeup/gpu/modal_judge2.py --run-id RUN-S-079
Outputs on aimo-features: /judge_v2/<run>/<judge_sid>/{answers.json, info.json}
"""
from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path

import modal

GPU_DIR = Path(__file__).resolve().parent
WORK = GPU_DIR.parent.parent
HF_CACHE, OUT = "/hf-cache", "/out"
VLLM_VERSION = "0.31.0"
QWEN, GPT_OSS = "Qwen/Qwen3.5-4B", "openai/gpt-oss-120b"
TIMEOUT_S = 60 * 60
BUDGET_S = 40 * 60
CHUNK = {QWEN: 16, GPT_OSS: 4}
ITEMS = GPU_DIR / "data" / "items_v2.jsonl.gz"
_ENV = {"HF_HOME": HF_CACHE, "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
        "VLLM_USE_FLASHINFER_SAMPLER": "0"}

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(f"vllm=={VLLM_VERSION}", "transformers==5.13.0", "numpy")
    .env(_ENV)
    .add_local_dir(str(WORK / "v1"), "/root/work/v1", ignore=["__pycache__", "*.pyc"])
    .add_local_file(str(WORK / "tools" / "oracle_core.py"), "/root/work/tools/oracle_core.py")
    .add_local_file(str(WORK / "judge" / "judge_v1.py"), "/root/work/judge/judge_v1.py")
    .add_local_file(str(GPU_DIR / "judge_v2.py"), "/root/work/judge/judge_v2.py")
    .add_local_file(str(ITEMS), "/root/work/data/items_v2.jsonl.gz")
)
hf_vol = modal.Volume.from_name("aimo-hf-cache")
out_vol = modal.Volume.from_name("aimo-features", create_if_missing=True)
app = modal.App("aimo-judge-v2")


def build_requests(items, j2, render, encode) -> list[dict]:
    jv = j2.jv
    reqs = []
    for it in items:
        if it["qset"] == "full":
            px = j2.user_prefix_cross(it["problem"], it["traces"])
            for j, (qid, _, q) in enumerate(jv.CROSS):
                reqs.append({"key": it["key"], "qid": qid, "k": None, "group": f"{it['key']}|x", "first": j == 0,
                             "ids": encode(render(j2.SYSTEM, j2.with_question(px, q)))})
        per = (jv.PER_SAMPLE if it["qset"] == "full" else ()) + j2.NEW_PER_SAMPLE
        for k, t in enumerate(it["traces"]):
            ps = j2.user_prefix_single(it["problem"], t)
            for j, (qid, _, q) in enumerate(per):
                reqs.append({"key": it["key"], "qid": qid, "k": k, "group": f"{it['key']}|{k}", "first": j == 0,
                             "ids": encode(render(j2.SYSTEM, j2.with_question(ps, q)))})
        qid, _, q = j2.Q_DIFF
        reqs.append({"key": it["key"], "qid": qid, "k": None, "group": f"{it['key']}|d", "first": True,
                     "ids": encode(render(j2.DIFFICULTY_SYSTEM, j2.with_question(j2.user_problem_only(it["problem"]), q)))})
    return reqs


def render_for(judge_model: str, tok, j2):
    def render(system: str, user: str) -> str:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if "gpt-oss" in judge_model:
            r = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="low")
            return r + "<|channel|>final<|message|>"
        try:
            r = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            r = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return j2.close_thinking(r)
    return render


def _key(r) -> str:
    return f"{r['key']}|{r['qid']}|{'' if r['k'] is None else r['k']}"


def _judge_impl(run_id: str, judge_model: str, budget_s: int) -> dict:
    sys.path[:0] = ["/root/work/v1", "/root/work/judge", "/root/work/tools"]
    import judge_v2 as j2
    import oracle_core as oc
    import runtime as rt
    from vllm import SamplingParams

    t_start = time.time()
    out_dir = Path(OUT) / "judge_v2" / run_id / judge_model.replace("/", "__")
    out_dir.mkdir(parents=True, exist_ok=True)
    ans_path = out_dir / "answers.json"
    done = json.loads(ans_path.read_text()) if ans_path.exists() else {}
    with gzip.open("/root/work/data/items_v2.jsonl.gz", "rt", encoding="utf-8") as fh:
        items = [json.loads(l) for l in fh if l.strip()]
    order = {"lab": 0, "train": 1, "dev": 2}  # the clean lab first: it is the confirmation
    items.sort(key=lambda it: (order[it["src"]], it["key"]))
    tok, tinfo = rt.load_tokenizer(judge_model)
    yes_ids, no_ids = j2.answer_token_ids(lambda s: tok.encode(s, add_special_tokens=False))
    render = render_for(judge_model, tok, j2)
    t0 = time.time()
    reqs = build_requests(items, j2, render, lambda s: rt.encode_prompt(tok, s))
    max_len = int(-(-(max(len(r["ids"]) for r in reqs) + 16) // 256) * 256)
    info = {"run_id": run_id, "judge": judge_model, "version": j2.VERSION, "n_items": len(items),
            "n_requests": len(reqs), "prompt_tokens": sum(len(r["ids"]) for r in reqs), "max_model_len": max_len,
            "tokenize_s": round(time.time() - t0, 1), **tinfo}
    print(f"[judge2] {json.dumps(info)}", flush=True)
    llm = oc.make_engine(judge_model, max_len, info)
    if llm is None:
        raise RuntimeError(f"no vLLM engine: {info.get('engine_errors')}")
    sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20, detokenize=False, skip_special_tokens=False)

    def run(batch):
        if not batch:
            return
        outs = llm.generate([{"prompt_token_ids": r["ids"]} for r in batch], sp, use_tqdm=False)
        for r, o in zip(batch, outs):
            lp = o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}
            top = {int(t): float(v.logprob) for t, v in lp.items()}
            p, mass = j2.p_yes(top, yes_ids, no_ids)
            done[_key(r)] = {"p_yes": p, "mass": round(mass, 4)}

    can = [next(r for r in reqs if r["qid"] == "Q1"), next(r for r in reqs if r["qid"] == "Q3")]
    run(can)
    info["canary"] = [done[_key(r)] for r in can]
    print(f"[judge2] canary {info['canary']}", flush=True)
    if all(a["mass"] < 0.2 for a in info["canary"]):
        info["error"] = "canary: < 20% mass on Yes/No"
        (out_dir / "info.json").write_text(json.dumps(info, indent=1, default=str)); out_vol.commit()
        raise RuntimeError(info["error"])
    keys = [it["key"] for it in items]
    chunks, t_gen, ck_n = [], time.time(), CHUNK[judge_model]
    for c0 in range(0, len(keys), ck_n):
        if time.time() - t_gen > budget_s:
            info["budget_stopped_at_item"] = c0
            break
        ck = set(keys[c0:c0 + ck_n])
        todo = [r for r in reqs if r["key"] in ck and _key(r) not in done]
        tc = time.time()
        run([r for r in todo if r["first"]])
        run([r for r in todo if not r["first"]])
        chunks.append({"items": c0, "requests": len(todo), "s": round(time.time() - tc, 1)})
        ans_path.write_text(json.dumps(done)); out_vol.commit()
        print(f"[judge2] chunk {chunks[-1]}", flush=True)
    info.update(chunks=chunks, gen_s=round(time.time() - t_gen, 1), total_s=round(time.time() - t_start, 1),
                n_answers=len(done), mass_lt_0_5=sum(v["mass"] < 0.5 for v in done.values()))
    (out_dir / "info.json").write_text(json.dumps(info, indent=1, default=str)); out_vol.commit()
    return {k: v for k, v in info.items() if k != "chunks"}


@app.function(image=vllm_image, gpu="A100-80GB", cpu=8, memory=32768, timeout=TIMEOUT_S,
              volumes={HF_CACHE: hf_vol, OUT: out_vol})
def judge_a100(run_id: str, judge_model: str = QWEN) -> dict:
    return _judge_impl(run_id, judge_model, BUDGET_S)


@app.function(image=vllm_image, gpu="H100", cpu=8, memory=65536, timeout=TIMEOUT_S,
              volumes={HF_CACHE: hf_vol, OUT: out_vol})
def judge_h100(run_id: str, judge_model: str = GPT_OSS) -> dict:
    return _judge_impl(run_id, judge_model, BUDGET_S)


@app.function(image=vllm_image, cpu=1, memory=2048, timeout=2 * TIMEOUT_S + 15 * 60, volumes={OUT: out_vol})
def driver(run_id: str) -> dict:
    res = {}
    for name, fn, model in (("qwen", judge_a100, QWEN), ("gpt_oss", judge_h100, GPT_OSS)):
        try:
            res[name] = fn.remote(run_id, model)
        except Exception as exc:  # noqa: BLE001
            res[name] = {"error": f"{type(exc).__name__}: {str(exc)[:600]}"}
        print(f"[driver] {name} {json.dumps(res[name], default=str)[:600]}", flush=True)
    p = Path(OUT) / "judge_v2" / run_id / "summary.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=1, default=str)); out_vol.commit()
    return res


def _check_ledger(run_id: str) -> None:
    rows = [json.loads(l) for l in (WORK / "compute_ledger.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    hit = [r for r in rows if r.get("run_id") == run_id]
    if not hit or hit[-1].get("actual_dollars") is not None:
        raise SystemExit(f"refusing to launch: no open ledger estimate for {run_id}")


@app.local_entrypoint()
def main(run_id: str):
    _check_ledger(run_id)
    h = driver.spawn(run_id)
    print(f"spawned judge2 driver {h.object_id}; outputs at judge_v2/{run_id}/")
