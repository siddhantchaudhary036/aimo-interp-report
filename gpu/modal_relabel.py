"""Modal app `aimo-relabel-v1` (G2, report): test-retest of the clean-lab labels with fresh seeds.
**Agent: Siddhant's agent** (2026-11-03). Re-runs Meghna's exact labelling recipe (03-label-lab/modal_label_lab.py:
vLLM 0.31.0, runtime.build_prompt, T 1.0 / top-k 40 / top-p 0.95, cap 8,192, forced greedy answer for capped
samples, correct = integer equal to gold) on the 7 mixed problems x Qwen / Skywork / DeepSeek, with NEW seeds:
original k 16, distractor k 10, rephrase k 10 (756 samples). One A100 per model, one spawned driver, weights
downloaded into this workspace's aimo-hf-cache if missing. Outputs: /out/relabel_v1/<run>/<sid>/samples.jsonl.

  $env:PYTHONIOENCODING='utf-8'; modal run --detach SIDDHANT_WORK/writeup/gpu/modal_relabel.py --run-id RUN-S-081
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import modal

GPU_DIR = Path(__file__).resolve().parent
WORK = GPU_DIR.parent.parent
HF, OUT = "/hf-cache", "/out"
MODELS = ("Qwen/Qwen3.5-4B", "Skywork/Skywork-OR1-Math-7B", "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B")
MIXED = ("de06aa61e78c7081", "24714d3485caa846", "01356db932829c9b", "05fb0529eaff6adf", "8c9f30cf33313ad1",
         "d4ac69212a129d03", "da5b45fda997dc49")
CAP, K0, KV = 8192, 16, 10
SEED_BASE = 55_550_000          # Meghna used 9234 (+1_000_003 / +2_000_003); new and disjoint
TIMEOUT_S = 60 * 60   # hard cap: 3 x A100 x 60 min = $8.4 worst case

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.31.0", "transformers==5.13.0", "numpy")
    .env({"HF_HOME": HF, "HF_HUB_OFFLINE": "0", "VLLM_USE_FLASHINFER_SAMPLER": "0", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(str(WORK / "v1"), "/root/work/v1", ignore=["__pycache__", "*.pyc"])
    .add_local_file(str(WORK / "tools" / "oracle_core.py"), "/root/work/tools/oracle_core.py")
)
hf_vol = modal.Volume.from_name("aimo-hf-cache", create_if_missing=True)
out_vol = modal.Volume.from_name("aimo-features", create_if_missing=True)
app = modal.App("aimo-relabel-v1")


def tasks() -> list[dict]:
    probs = {json.loads(l)["cc_id"]: json.loads(l) for l in
             (WORK / "data" / "heldout-meghna" / "problems.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    var = {json.loads(l)["problem_id"]: json.loads(l) for l in
           (GPU_DIR / "data" / "variants_meghna.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    out = []
    for pid in MIXED:
        p, v = probs[pid], var[pid]
        base = SEED_BASE + int(pid[:8], 16) % 1_000_000
        for fam, text, k, seed in (("original", p["problem"], K0, base),
                                   ("distractor", p["problem"] + " " + v["distractor_sentence"], KV, base + 1_000_003),
                                   ("rephrase", v["rephrase"], KV, base + 2_000_003)):
            out.append({"problem_id": pid, "family": fam, "text": text, "k": k, "seed": seed, "gold": int(p["gold"])})
    return out


@app.function(image=image, gpu="A100-80GB", cpu=8, memory=32768, timeout=TIMEOUT_S,
              volumes={HF: hf_vol, OUT: out_vol})
def relabel(run_id: str, model_id: str, tasks: list[dict]) -> dict:
    sys.path[:0] = ["/root/work/v1", "/root/work/tools"]
    from huggingface_hub import snapshot_download
    from vllm import SamplingParams
    import oracle_core as oc
    import runtime as rt

    t0 = time.time()
    snapshot_download(model_id, ignore_patterns=["original/*", "*.pth", "*.bin"])
    hf_vol.commit()
    dl_s = time.time() - t0
    out = Path(OUT) / "relabel_v1" / run_id / model_id.replace("/", "__")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "samples.jsonl"
    done = set()
    if path.exists():
        for l in path.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                done.add((r["problem_id"], r["family"]))
    tok, tinfo = rt.load_tokenizer(model_id)
    stops = oc.stop_ids_for(rt, model_id, tok)
    enc = {(t["problem_id"], t["family"]): rt.encode_prompt(tok, rt.build_prompt(tok, t["text"])) for t in tasks}
    max_len = int((max(len(v) for v in enc.values()) + CAP + 64 + 255) // 256 * 256)
    info: dict = {}
    llm = oc.make_engine(model_id, max_len, info)
    if llm is None:
        raise RuntimeError(f"engine failed: {info.get('engine_errors')}")
    gen_s, n_tok, n = 0.0, 0, 0
    todo = [t for t in tasks if (t["problem_id"], t["family"]) not in done]
    pids = list(dict.fromkeys(t["problem_id"] for t in todo))
    # chunks of 4 problems (144 sequences): good batching, and each chunk is committed so a timeout keeps work
    for c0 in range(0, len(pids), 4):
        if time.time() - t0 > TIMEOUT_S - 20 * 60:
            break
        part = [t for t in todo if t["problem_id"] in set(pids[c0:c0 + 4])]
        params = [SamplingParams(n=t["k"], temperature=1.0, top_k=40, top_p=0.95, max_tokens=CAP, seed=t["seed"],
                                 stop_token_ids=list(stops), detokenize=False) for t in part]
        tg = time.time()
        outs = llm.generate([{"prompt_token_ids": enc[(t["problem_id"], t["family"])]} for t in part], params,
                            use_tqdm=False)
        gen_s += time.time() - tg
        pending, recs = [], []
        for t, res in zip(part, outs):
            for i, ch in enumerate(res.outputs):
                ids, lps = oc._out_ids_lps(ch)
                fin = ch.finish_reason == "stop"
                if fin:
                    ids, lps = oc.strip_stop(ids, lps, set(stops))
                r = {"problem_id": t["problem_id"], "family": t["family"], "k": i, "seed": t["seed"],
                     "gold": t["gold"], "model_id": model_id, "n_tokens": len(ids), "finished": fin}
                recs.append((r, ids, enc[(t["problem_id"], t["family"])]))
                n_tok += len(ids)
                if not fin:
                    pending.append(len(recs) - 1)
        forced = oc.force_answers_vllm(llm, rt, tok, stops, [(recs[j][2], recs[j][1]) for j in pending])
        fmap = {j: f["answer"] for j, f in zip(pending, forced)}
        with path.open("a") as fh:
            for j, (r, ids, _p) in enumerate(recs):
                ans = rt.parse_answer(tok.decode(ids, skip_special_tokens=False)) if r["finished"] else fmap.get(j)
                r["answer_final"] = ans
                r["correct"] = isinstance(ans, int) and not isinstance(ans, bool) and ans == r["gold"]
                fh.write(json.dumps(r) + "\n")
                n += 1
        out_vol.commit()
        print(f"[{model_id}] chunk {c0}: {len(recs)} samples, gen {gen_s:.0f}s, {n_tok / max(gen_s, 1):.0f} tok/s",
              flush=True)
    timing = {"model_id": model_id, "download_s": round(dl_s, 1), "engine_init_s": info.get("engine_init_s"),
              "gen_s": round(gen_s, 1), "n_samples": n, "new_tokens": n_tok,
              "tok_s": round(n_tok / gen_s, 1) if gen_s else None, "wall_s": round(time.time() - t0, 1), **tinfo}
    (out / "timing.json").write_text(json.dumps(timing, indent=1, default=str))
    out_vol.commit()
    del llm
    oc._cleanup()
    return timing


@app.function(image=image, cpu=1, memory=2048, timeout=TIMEOUT_S + 20 * 60, volumes={OUT: out_vol})
def driver(run_id: str, tasks: list[dict]) -> dict:
    res = []
    for m, r in zip(MODELS, relabel.starmap([(run_id, m, tasks) for m in MODELS], return_exceptions=True,
                                             wrap_returned_exceptions=False)):
        if isinstance(r, BaseException):
            r = {"model_id": m, "error": f"{type(r).__name__}: {str(r)[:800]}"}
        res.append(r)
        print(f"[driver] {json.dumps(r, default=str)[:800]}", flush=True)
    p = Path(OUT) / "relabel_v1" / run_id / "summary.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=1, default=str)); out_vol.commit()
    return {"n": len(res)}


@app.local_entrypoint()
def main(run_id: str):
    t = tasks()
    assert len(t) == 21 and sum(x["k"] for x in t) == 252, (len(t), sum(x["k"] for x in t))
    h = driver.spawn(run_id, t)
    print(f"spawned relabel driver {h.object_id}: 3 models x 252 samples, cap {CAP}")
