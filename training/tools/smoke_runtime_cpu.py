#!/usr/bin/env python3
"""CPU smoke of the shared runtime (REC-S-005). **Agent: Siddhant's agent**.

Exercises the exact code path the Modal jobs and the bundle use, on CPU, with no competition
weights (the laptop has 7.6 GiB RAM and no GPU):
  A. Qwen/Qwen2.5-0.5B-Instruct (locally cached) on 3 small-train rows: prompt build, prefill
     features (Min-K%, entropy, 5-depth states), no-CoT answers, batch-composition parity
     (batch 3 vs batch 1), K=2 capped sampling with forced answers at caps 16/32, tail
     confidence, and an already-expired deadline.
  B. A tiny random-weight Qwen3.5 (real Qwen3.5-4B config and tokenizer, 4 layers, hybrid
     linear attention) saved as Qwen3_5ForConditionalGeneration, to test the multimodal-class
     load path, the layer discovery and left-padded prefill on the hybrid architecture.
Outputs go to SIDDHANT_WORK/data/smoke/<RUN>/ (gitignored). Numbers are meaningless; the
checks are plumbing, finiteness and parity.

Run from the repo root:
  .venv\\Scripts\\python.exe SIDDHANT_WORK/tools/smoke_runtime_cpu.py --run RUN-S-010
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "v1"))

import runtime as rt  # noqa: E402

SMOKE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SCALARS = ("min10", "min20", "nll_mean", "nll_per_char", "last_entropy", "nocot_logconf")


def peak_rss_gb() -> float | None:
    try:
        import psutil
        info = psutil.Process().memory_info()
        return round(getattr(info, "peak_wset", info.rss) / 2**30, 2)
    except Exception:  # noqa: BLE001 - psutil not installed
        return None


def load_rows(n: int) -> list[dict]:
    path = WORK / "data" / "train-main-v2" / "rows_small.jsonl"
    rows, seen = [], set()
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if row["problem"] in seen:
                continue
            seen.add(row["problem"])
            rows.append(row)
            if len(rows) == n:
                break
    return rows


def max_diff(a, b) -> float:
    return max(abs(x - y) for x, y in zip(a, b) if math.isfinite(x) and math.isfinite(y))


def check(cond: bool, msg: str, failures: list[str]) -> None:
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        failures.append(msg)


def part_a(problems, out_dir, failures) -> dict:
    import numpy as np

    t0 = time.time()
    model, tok, info = rt.load_model(SMOKE_MODEL, device="cpu")
    print(f"[A] loaded {info['class']} via {info['loaded_by']} in {info['load_s']} s; "
          f"layers {info['n_layers']}, stops {info['stop_ids']}, tokenizer {info['tokenizer_class']}")
    prompt = rt.build_prompt(tok, problems[0])
    check(prompt.startswith("<|im_start|>system\n" + rt.SYSTEM_PROMPT), "system prompt is solve.txt", failures)
    s, e = rt.problem_token_span(tok, prompt, problems[0])
    span_text = tok.decode(rt.encode_prompt(tok, prompt)[s:e])
    check(span_text.strip()[:40] == problems[0].strip()[:40], f"problem span decodes to the problem ({e - s} tokens)", failures)

    t1 = time.time()
    feats = rt.prefill_features(model, tok, problems, batch_size=3, nocot=True)
    prefill_s = time.time() - t1
    single = rt.prefill_features(model, tok, problems, batch_size=1, nocot=True)
    for key in SCALARS:
        check(all(math.isfinite(v) for v in feats[key]), f"{key} finite: {[round(v, 3) for v in feats[key]]}", failures)
    check(feats["last_state"].shape == (len(problems), 5, model.config.hidden_size), f"last_state shape {feats['last_state'].shape}", failures)
    check(bool(np.isfinite(feats["last_state"].astype(np.float32)).all() and np.isfinite(feats["mean_state"].astype(np.float32)).all()), "states finite", failures)
    parity = {k: max_diff(feats[k], single[k]) for k in SCALARS}
    parity["last_state"] = float(np.abs(feats["last_state"].astype(np.float32) - single["last_state"].astype(np.float32)).max())
    parity["mean_state"] = float(np.abs(feats["mean_state"].astype(np.float32) - single["mean_state"].astype(np.float32)).max())
    check(max(parity[k] for k in SCALARS) < 1e-3, f"batch-3 vs batch-1 scalar parity {max(parity[k] for k in SCALARS):.2e}", failures)
    check(parity["last_state"] < 5e-2, f"batch-3 vs batch-1 state parity {parity['last_state']:.2e}", failures)
    check(feats["nocot_answer"] == single["nocot_answer"], f"nocot answers stable {feats['nocot_answer']}", failures)

    t2 = time.time()
    samp = rt.sample_capped(model, tok, problems[:2], K=2, caps=(16, 32), seed=1234, batch_size=4, tail_conf=True)
    sample_s = time.time() - t2
    for c in (16, 32):
        check(all(len(a) == 2 for a in samp["answers"][c]), f"cap {c}: K answers per row {samp['answers'][c]}", failures)
    unfinished = [not f for row in samp["finished"] for f in row]
    check(all(samp["forced"][32][i][k] == (not samp["finished"][i][k] or samp["n_tokens"][i][k] > 32)
              for i in range(2) for k in range(2)), "forced iff unfinished within cap", failures)
    check(all(math.isfinite(x) for row in samp["tail_conf"] for x in row), "tail_conf finite", failures)
    print(f"[A] sampling: {samp['new_tokens']} new tokens in {samp['gen_s']} s ({samp['tok_s']} tok/s), "
          f"unfinished {sum(unfinished)}/4, agreement@32 {samp['agreement'][32]}")

    t3 = time.time()
    late = rt.sample_capped(model, tok, problems[:1], K=2, caps=(32,), deadline_ts=time.time() - 1, batch_size=2)
    check(late["deadline_tripped"] and all(late["forced"][32][0]) and late["n_tokens"][0] == [0, 0],
          f"expired deadline -> no sampling, forced answers {late['answers'][32]} in {time.time() - t3:.1f} s", failures)

    rt.free_model(model)
    del model
    rows = []
    for i, p in enumerate(problems):
        rows.append({"row": i, **{k: feats[k][i] for k in SCALARS}, "nocot_answer": feats["nocot_answer"][i],
                     "nocot_conf": feats["nocot_conf"][i], "n_prompt_tokens": feats["n_prompt_tokens"][i],
                     "n_problem_tokens": feats["n_problem_tokens"][i]})
    import csv
    with (out_dir / "features.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(out_dir / "states_qwen25_05b.npz", last_state=feats["last_state"],
                        mean_state=feats["mean_state"], layers=np.array(feats["layers"]))
    with (out_dir / "samples.jsonl").open("w", encoding="utf-8") as fh:
        for i in range(2):
            fh.write(json.dumps({"row": i, "answers_16": samp["answers"][16][i], "answers_32": samp["answers"][32][i],
                                 "n_tokens": samp["n_tokens"][i], "finished": samp["finished"][i],
                                 "forced_32": samp["forced"][32][i], "tail_conf": samp["tail_conf"][i],
                                 "text_tail": [t[-200:] for t in samp["texts_tail"][i]]}, ensure_ascii=False) + "\n")
    return {"load": info, "prefill_s": round(prefill_s, 2), "sample_s": round(sample_s, 2),
            "tok_s": samp["tok_s"], "parity": parity, "total_s": round(time.time() - t0, 1),
            "nocot_answer": feats["nocot_answer"], "agreement_32": samp["agreement"][32]}


def part_b(problems, failures) -> dict:
    """Tiny random Qwen3.5 checkpoint saved with the multimodal class."""
    import numpy as np
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText

    t0 = time.time()
    cfg = AutoConfig.from_pretrained("Qwen/Qwen3.5-4B", local_files_only=True)
    tc = cfg.text_config
    tc.num_hidden_layers, tc.hidden_size, tc.intermediate_size = 4, 64, 128
    tc.num_attention_heads, tc.num_key_value_heads, tc.head_dim = 2, 1, 32
    tc.layer_types = ["linear_attention"] * 3 + ["full_attention"]
    tc.linear_num_key_heads = tc.linear_num_value_heads = 2
    tc.linear_key_head_dim = tc.linear_value_head_dim = 16
    vc = cfg.vision_config
    vc.depth, vc.hidden_size, vc.intermediate_size, vc.num_heads, vc.out_hidden_size = 1, 32, 64, 2, 64
    if hasattr(vc, "deepstack_visual_indexes"):
        vc.deepstack_visual_indexes = []
    torch.manual_seed(0)
    tmp = Path(tempfile.mkdtemp(prefix="qwen35_tiny_"))
    try:
        AutoModelForImageTextToText.from_config(cfg).save_pretrained(tmp)
        rt.load_tokenizer("Qwen/Qwen3.5-4B")[0].save_pretrained(tmp)
        model, tok, info = rt.load_model(str(tmp), device="cpu")
        print(f"[B] tiny Qwen3.5 loaded as {info['class']} via {info['loaded_by']}; failed attempts {info['attempts_failed']}")
        check(info["class"] == "Qwen3_5ForCausalLM" and info["n_layers"] == 4, "Qwen3.5 multimodal checkpoint -> text-only causal LM, 0 missing keys", failures)
        prompt = rt.build_prompt(tok, problems[0])
        check(prompt.endswith("<|im_start|>assistant\n<think>\n"), "Qwen3.5 template opens <think>", failures)
        feats = rt.prefill_features(model, tok, problems, batch_size=3, nocot=True)
        single = rt.prefill_features(model, tok, problems, batch_size=1, nocot=False)
        check(all(math.isfinite(v) for k in SCALARS[:5] for v in feats[k]), "hybrid-attention prefill scalars finite", failures)
        d = max(max_diff(feats[k], single[k]) for k in SCALARS[:5])
        ds = float(np.abs(feats["last_state"].astype(np.float32) - single["last_state"].astype(np.float32)).max())
        check(d < 1e-3 and ds < 5e-2, f"left-padding parity on linear attention: scalars {d:.2e}, states {ds:.2e}", failures)
        samp = rt.sample_capped(model, tok, problems[:1], K=2, caps=(8,), batch_size=2)
        check(len(samp["answers"][8][0]) == 2, f"hybrid sampling + forced answer runs {samp['answers'][8]}", failures)
        rt.free_model(model)
        del model
        return {"load": info, "parity_scalars": d, "parity_states": ds, "total_s": round(time.time() - t0, 1)}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="RUN-S-010")
    ap.add_argument("--rows", type=int, default=3)
    args = ap.parse_args()
    out_dir = WORK / "data" / "smoke" / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.rows)
    problems = [r["problem"] for r in rows]
    print(f"{len(problems)} train rows: {[r['model_id'] for r in rows]}")
    failures: list[str] = []
    t0 = time.time()
    summary = {"run": args.run, "rows": [{"model_id": r["model_id"], "problem_hash": r["problem_hash"]} for r in rows]}
    summary["A_qwen25_05b"] = part_a(problems, out_dir, failures)
    summary["B_tiny_qwen35"] = part_b(problems, failures)
    summary.update({"wall_s": round(time.time() - t0, 1), "peak_rss_gb": peak_rss_gb(),
                    "failures": failures, "status": "OK" if not failures else "FAILED"})
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"status {summary['status']}; wall {summary['wall_s']} s; peak RSS {summary['peak_rss_gb']} GB; wrote {out_dir}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
