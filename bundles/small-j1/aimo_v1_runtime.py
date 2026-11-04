"""Shared runtime for Small-track v1: prompts, answer parsing, forced answers, prefill features.

**Agent: Siddhant's agent** (REC-S-005, REC-S-032 scaffold). One module imported by BOTH the
Modal extraction jobs and the submission bundle, so training and evaluation features come from
the exact same code (steering rule 8; `.kiro/steering/submission-contract.md` "Train/eval parity").
The definitions follow the frozen pre-registration `SIDDHANT_WORK/preregistration.md` §2 and
amendment A2.

Import-safe on CPU and in a Modal local entrypoint: the module top level imports only the
standard library. numpy / torch / transformers are imported inside the functions that need them.
No network: every `from_pretrained` uses `local_files_only=True`.

Per-model template facts (rendered with the real tokenizers under transformers 5.13.0, 2026-10-10):

| model | generation prompt ends with | BOS in template | `<think>` ids | notes |
|---|---|---|---|---|
| Qwen/Qwen3.5-4B | `<|im_start|>assistant\\n<think>\\n` | none | 1 token | config class `Qwen3_5ForConditionalGeneration` (vision tower); loads text-only as `Qwen3_5ForCausalLM` with 0 missing keys; hybrid linear attention (torch fallback without fla kernels); no generation_config.json, eos `<|im_end|>` |
| Skywork/Skywork-OR1-Math-7B | `<｜Assistant｜><think>\\n` | yes | 1 token | template already has BOS, so never `add_special_tokens=True` (it doubles BOS) |
| allenai/Olmo-3-7B-Think | `<|im_start|>assistant\\n<think>` (no newline) | none | 3 tokens | template appends " You do not currently have access to any functions. <functions></functions>" to the system prompt; eos ids [100265 `<|im_end|>`, 100257]; generation_config default T=0.6 is overridden |
| deepseek-ai/DeepSeek-R1-0528-Qwen3-8B | `<｜Assistant｜>` (no think tag; the model emits `<think>` itself) | yes | 1 token | no generation_config.json; **AutoTokenizer returns a broken LlamaTokenizer that drops spaces** (Metaspace instead of byte-level); `load_tokenizer` detects it and uses PreTrainedTokenizerFast on the same tokenizer.json |

Public API (signatures are stable; the Modal jobs and the bundle import these):
    SYSTEM_PROMPT, DECODING, SMALL_MODELS, NO_ANSWER, DEFAULT_DEPTHS
    safe_id(model_id) -> str
    build_prompt(tokenizer, problem) -> str
    encode_prompt(tokenizer, prompt) -> list[int]
    think_open_at_end(prompt) -> bool
    problem_token_span(tokenizer, prompt, problem) -> (start, end)
    forced_answer_suffix(generated_text) -> str
    nocot_suffix(prompt) -> str
    parse_answer(text) -> int | str | None
    normalize_answer(raw) -> int | str | None
    agreement(answers) -> (modal_answer, fraction)
    load_tokenizer(model_id) -> (tokenizer, info)
    load_model(model_id, device=None, dtype=None) -> (model, tokenizer, info)
    free_model(model) -> None
    stop_token_ids(model, tokenizer) -> list[int]
    depth_layers(n_layers, depths) -> list[int]
    prefill_features(model, tokenizer, problems, depths=DEFAULT_DEPTHS, batch_size=8,
                     nocot=True, keep_states=True) -> dict
    nocot_answers(model, tokenizer, problems, batch_size=8, max_new_tokens=12) -> dict
    force_answers(model, tokenizer, prefixes, batch_size=16, max_new_tokens=12) -> list[dict]
    sample_capped(model, tokenizer, problems, K, caps, deadline_ts=None, seed=1234,
                  batch_size=None, tail_conf=False, tail_tokens=512) -> dict
    tail_window(gen_ids, think_close_ids, n) -> (start, end)
    Deadline(n_problems, per_case_s=150.0, load_s=0.0, safety=0.85)
    zscore(values, mean, std) -> list[float];  centre_by_group(values, groups) -> list[float]
"""

from __future__ import annotations

import gc
import math
import re
import time
from collections import Counter

__all__ = [
    "SYSTEM_PROMPT", "DECODING", "SMALL_MODELS", "NO_ANSWER", "DEFAULT_DEPTHS",
    "safe_id", "build_prompt", "encode_prompt", "think_open_at_end", "problem_token_span",
    "forced_answer_suffix", "nocot_suffix", "parse_answer", "normalize_answer", "agreement",
    "load_tokenizer", "load_model", "free_model", "stop_token_ids", "depth_layers", "prefill_features",
    "nocot_answers", "force_answers", "sample_capped", "tail_window", "Deadline",
    "zscore", "centre_by_group",
]

# --------------------------------------------------------------------------- constants

# AGENT_COMPETITION_CONTEXT/reference-repos/baselines/prompts/solve.txt, byte for byte
# (sha256 2455C1A0...C234, checked by SIDDHANT_WORK/tests/test_runtime.py).
SYSTEM_PROMPT = (
    "You are a precise math problem solver. Solve the given problem step by step, then output "
    "your final answer on the last line in the exact format:\n"
    "ANSWER: <your answer>\n"
    "This result should be an integer value or NaN if the given problem does not have a solution.\n"
)

# Labelling decoding (train-main-v2 card): T=1.0, top_k 40, top_p 0.95, thinking on.
DECODING = {"temperature": 1.0, "top_k": 40, "top_p": 0.95}

SMALL_MODELS = (
    "Qwen/Qwen3.5-4B",
    "Skywork/Skywork-OR1-Math-7B",
    "allenai/Olmo-3-7B-Think",
    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
)

NO_ANSWER = None  # explicit no-answer category: never equal to any answer, including itself
DEFAULT_DEPTHS = (0.25, 0.40, 0.50, 0.60, 0.75)
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
NOCOT_CANONICAL = "<think>\n\n</think>\n\nANSWER:"
FORCED_MAX_NEW_TOKENS = 12


def safe_id(model_id: str) -> str:
    """File-system safe model id: `Qwen/Qwen3.5-4B` -> `Qwen__Qwen3.5-4B`."""
    return str(model_id).replace("/", "__")


# --------------------------------------------------------------------------- prompts

def build_prompt(tokenizer, problem: str) -> str:
    """solve.txt system prompt + problem as the user turn, generation prompt on, model-default
    thinking (no template kwargs, so every model uses its own default)."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": str(problem)},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def encode_prompt(tokenizer, prompt: str) -> list[int]:
    """Token ids of a rendered prompt. The templates already carry any BOS they need, so
    special tokens are never added again (Skywork / DeepSeek would get a double BOS)."""
    return list(tokenizer(prompt, add_special_tokens=False)["input_ids"])


def think_open_at_end(prompt: str) -> bool:
    """True when the generation prompt already opened the thinking block (Qwen3.5, Skywork, Olmo)."""
    return prompt.rstrip("\n").endswith(THINK_OPEN)


def _problem_char_span(prompt: str, problem: str) -> tuple[int, int]:
    for needle in (str(problem), str(problem).strip()):
        if needle:
            idx = prompt.rfind(needle)
            if idx >= 0:
                return idx, idx + len(needle)
    raise ValueError("problem text not found verbatim in the rendered prompt")


def problem_token_span(tokenizer, prompt: str, problem: str) -> tuple[int, int]:
    """[start, end) token indices of the user-turn problem text inside `encode_prompt(prompt)`.

    Uses the fast tokenizer's character offsets (a token belongs to the span if it overlaps
    the problem's characters). Falls back to prefix tokenization for slow tokenizers."""
    cs, ce = _problem_char_span(prompt, problem)
    try:
        enc = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc["offset_mapping"]
    except (NotImplementedError, KeyError, TypeError, ValueError):
        offsets = None
    if offsets:
        inside = [i for i, (a, b) in enumerate(offsets) if b > a and b > cs and a < ce]
        if not inside:
            raise ValueError("problem span maps to no tokens")
        return inside[0], inside[-1] + 1
    start = len(encode_prompt(tokenizer, prompt[:cs]))
    end = len(encode_prompt(tokenizer, prompt[:ce]))
    return start, end


def forced_answer_suffix(generated_text: str) -> str:
    """Suffix appended to a capped generation to force an answer (prereg §2)."""
    return "\nANSWER:" if THINK_CLOSE in generated_text else "\n</think>\n\nANSWER:"


def nocot_suffix(prompt: str) -> str:
    """Suffix that turns the generation prompt into `... <think>\\n\\n</think>\\n\\nANSWER:`,
    reusing a think tag the template already opened (prereg B2)."""
    for k in range(len(NOCOT_CANONICAL), len(THINK_OPEN) - 1, -1):
        if prompt.endswith(NOCOT_CANONICAL[:k]):
            return NOCOT_CANONICAL[k:]
    return NOCOT_CANONICAL


# --------------------------------------------------------------------------- answers

_ANSWER_RE = re.compile(r"ANSWER:\s*([^\n]+)")
_BOXED = "\\boxed"
_STRIP_TOKENS = ("\\(", "\\)", "\\[", "\\]", "$", "*", "`", " ", ",")


def _last_boxed(text: str) -> str | None:
    """Content of the last `\\boxed{...}`, with nested braces; None if absent or unbalanced."""
    start = text.rfind(_BOXED)
    while start >= 0:
        i = start + len(_BOXED)
        while i < len(text) and text[i] == " ":
            i += 1
        if i < len(text) and text[i] == "{":
            depth, j = 0, i
            while j < len(text):
                if text[j] == "{":
                    depth += 1
                elif text[j] == "}":
                    depth -= 1
                    if depth == 0:
                        return text[i + 1:j]
                j += 1
        start = text.rfind(_BOXED, 0, start)
    return None


def normalize_answer(raw):
    """Prereg §2 + amendment A2: strip `$`, spaces, commas, markdown `*`/backticks and
    `\\( \\) \\[ \\]`, then a trailing `.`; `int(float(x))` when integral, else lowercase string.
    Empty -> NO_ANSWER."""
    if raw is None:
        return NO_ANSWER
    s = str(raw).strip()
    boxed = _last_boxed(s)
    if boxed is not None:
        s = boxed
    for tok in _STRIP_TOKENS:
        s = s.replace(tok, "")
    s = s.strip().rstrip(".")
    if not s:
        return NO_ANSWER
    try:
        value = float(s)
        if math.isfinite(value) and value == int(value):
            return int(value)
    except (ValueError, OverflowError):
        pass
    return s.lower()


def parse_answer(text):
    """Text after the last `</think>` (else all of it); last `ANSWER:` line, else the last
    `\\boxed{...}`, else NO_ANSWER. Returns the normalized answer."""
    if text is None:
        return NO_ANSWER
    text = str(text)
    if THINK_CLOSE in text:
        text = text.rsplit(THINK_CLOSE, 1)[1]
    matches = _ANSWER_RE.findall(text)
    if matches:
        return normalize_answer(matches[-1])
    boxed = _last_boxed(text)
    if boxed is not None:
        return normalize_answer(boxed)
    return NO_ANSWER


def agreement(answers) -> tuple:
    """(modal answer, count of that answer / K). NO_ANSWER never matches; all-None -> (None, 0.0).
    Ties in the count go to the answer seen first."""
    answers = list(answers)
    if not answers:
        return NO_ANSWER, 0.0
    counts = Counter(a for a in answers if a is not NO_ANSWER)
    if not counts:
        return NO_ANSWER, 0.0
    best = max(counts.values())
    modal = next(a for a in answers if a is not NO_ANSWER and counts[a] == best)
    return modal, best / len(answers)


# --------------------------------------------------------------------------- loading

def _clean_generation_config(model, stop_ids, pad_id):
    """Replace the checkpoint's generation defaults (e.g. Olmo T=0.6, Qwen2.5 repetition
    penalty 1.1) with a neutral config so only our explicit decoding settings apply."""
    from transformers import GenerationConfig

    model.generation_config = GenerationConfig(
        eos_token_id=list(stop_ids), pad_token_id=pad_id, bos_token_id=None,
        do_sample=False, temperature=1.0, top_k=None, top_p=1.0, repetition_penalty=1.0,
    )


_TOKENIZER_PROBE = "Find the number of ordered pairs (a, b) with a+b = 1,000.\n  Then  compute x^2."


def load_tokenizer(model_id: str):
    """Tokenizer that encodes exactly like the checkpoint's tokenizer.json. Returns (tok, info).

    transformers 5.13 maps DeepSeek-R1-0528-Qwen3-8B (`tokenizer_class: LlamaTokenizerFast`) to
    a LlamaTokenizer that rebuilds a Metaspace pre-tokenizer and drops the spaces of byte-level
    BPE (" the" -> "the"). So the AutoTokenizer result is checked against the raw tokenizer.json
    on a probe string; on mismatch the generic PreTrainedTokenizerFast (same file, same chat
    template and special tokens) is used instead, and verified the same way."""
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    def _raw_ids():
        try:
            from huggingface_hub import hf_hub_download
            from tokenizers import Tokenizer
            path = hf_hub_download(model_id, "tokenizer.json", local_files_only=True) \
                if not _is_dir(model_id) else _join(model_id, "tokenizer.json")
            return Tokenizer.from_file(path).encode(_TOKENIZER_PROBE, add_special_tokens=False).ids
        except Exception:  # noqa: BLE001 - no tokenizer.json (slow-only tokenizer): nothing to check
            return None

    raw = _raw_ids()
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    info = {"tokenizer_class": type(tok).__name__, "tokenizer_replaced": False,
            "tokenizer_checked": raw is not None}
    if raw is not None and tok.encode(_TOKENIZER_PROBE, add_special_tokens=False) != raw:
        tok = PreTrainedTokenizerFast.from_pretrained(model_id, local_files_only=True)
        if tok.encode(_TOKENIZER_PROBE, add_special_tokens=False) != raw:
            raise RuntimeError(f"{model_id}: no tokenizer reproduces tokenizer.json")
        info.update(tokenizer_class=type(tok).__name__, tokenizer_replaced=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok, info


def _is_dir(path) -> bool:
    import os
    return os.path.isdir(str(path))


def _join(a, b) -> str:
    import os
    return os.path.join(str(a), b)


def load_model(model_id: str, device: str | None = None, dtype=None):
    """Load tokenizer + text model from the local cache (offline). Returns (model, tok, info).

    Tries AutoModelForCausalLM first and accepts it only if no weights are missing (Qwen3.5's
    multimodal checkpoint loads text-only as Qwen3_5ForCausalLM). Otherwise falls back to
    AutoModelForImageTextToText, then AutoModelForMultimodalLM. bf16 on CUDA, fp32 on CPU."""
    import torch
    from transformers import AutoModelForCausalLM
    from transformers import AutoModelForImageTextToText

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if dtype is None:
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    t0 = time.time()
    tok, tok_info = load_tokenizer(model_id)
    kwargs = {"dtype": dtype, "local_files_only": True}
    if device.startswith("cuda"):
        kwargs["device_map"] = device
    attempts, model, loaded_by, tried = [AutoModelForCausalLM, AutoModelForImageTextToText], None, None, []
    try:
        from transformers import AutoModelForMultimodalLM
        attempts.append(AutoModelForMultimodalLM)
    except ImportError:
        pass
    for auto_cls in attempts:
        try:
            candidate, linfo = auto_cls.from_pretrained(model_id, output_loading_info=True, **kwargs)
        except (ValueError, KeyError, OSError, TypeError) as exc:
            tried.append(f"{auto_cls.__name__}: {type(exc).__name__}: {str(exc)[:200]}")
            continue
        missing = [k for k in linfo.get("missing_keys", []) if "lm_head" not in k]
        if missing:
            tried.append(f"{auto_cls.__name__}: {len(missing)} missing keys, e.g. {missing[:2]}")
            del candidate
            gc.collect()
            continue
        model, loaded_by = candidate, auto_cls.__name__
        break
    if model is None:
        raise RuntimeError(f"could not load {model_id}: {tried}")
    if not device.startswith("cuda"):
        model.to(device)
    model.eval()
    stops = stop_token_ids(model, tok)
    _clean_generation_config(model, stops, tok.pad_token_id)
    layers = _decoder_layers(model)
    info = {
        "model_id": model_id, "class": type(model).__name__, "loaded_by": loaded_by,
        "attempts_failed": tried, "dtype": str(dtype), "device": device,
        "n_layers": len(layers), "stop_ids": stops, "pad_id": tok.pad_token_id,
        "load_s": round(time.time() - t0, 2), **tok_info,
    }
    return model, tok, info


def free_model(model) -> None:
    """Drop the caller's reference first (`model = None`); this frees cached VRAM."""
    import torch

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def stop_token_ids(model, tokenizer) -> list[int]:
    """eos ids from the checkpoint's generation_config, the tokenizer eos and `<|im_end|>`."""
    ids: list[int] = []
    gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    for value in (gen_eos, tokenizer.eos_token_id):
        if value is None:
            continue
        ids.extend(value if isinstance(value, (list, tuple)) else [value])
    unk = tokenizer.unk_token_id
    for special in ("<|im_end|>",):
        tid = tokenizer.convert_tokens_to_ids(special)
        if isinstance(tid, int) and tid != unk and tid >= 0:
            ids.append(tid)
    return sorted({int(i) for i in ids})


def _decoder_layers(model):
    """The transformer block ModuleList (`model.layers` or `model.language_model.layers`)."""
    import torch

    cfg = getattr(model.config, "text_config", None) or model.config
    n = getattr(cfg, "num_hidden_layers", None)
    best = None
    for name, module in model.named_modules():
        if name.endswith("layers") and isinstance(module, torch.nn.ModuleList) and len(module) == n:
            if "visual" in name or "vision" in name:
                continue
            if best is None or "language_model" in name:
                best = module
    if best is None:
        raise RuntimeError("decoder layer list not found")
    return best


def depth_layers(n_layers: int, depths=DEFAULT_DEPTHS) -> list[int]:
    """Number of decoder blocks applied at each relative depth: round(d * L), clipped to [1, L].
    The feature at depth d is the residual stream after that many blocks (hidden_states[k])."""
    return [min(n_layers, max(1, int(round(d * n_layers)))) for d in depths]


# --------------------------------------------------------------------------- tensors

def _left_pad(seqs, pad_id, device):
    import torch

    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, width - len(s):] = torch.tensor(s, dtype=torch.long)
        mask[i, width - len(s):] = 1
    return ids.to(device), mask.to(device)


def _device_of(model):
    return next(model.parameters()).device


def _supports_logits_to_keep(model) -> bool:
    import inspect

    try:
        return "logits_to_keep" in inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return False


def _min_k(values, frac):
    k = max(1, int(math.ceil(frac * len(values))))
    return float(sum(sorted(values)[:k]) / k)


# --------------------------------------------------------------------------- prefill

def prefill_features(model, tokenizer, problems, depths=DEFAULT_DEPTHS, batch_size: int = 8,
                     nocot: bool = True, keep_states: bool = True) -> dict:
    """One teacher-forced pass over each rendered prompt (no generation unless `nocot`).

    Returns a dict with one entry per problem, in input order:
      n_prompt_tokens, n_problem_tokens (int lists);
      min10, min20 (mean of the lowest 10% / 20% problem-token log-probs), nll_mean,
      nll_per_char (problem tokens only), last_entropy (nats, next-token distribution at the
      last prompt position) as float lists;
      last_state, mean_state: float16 arrays [n, len(depths), hidden] (last prompt token, and
      mean over problem tokens) when keep_states;
      layers (blocks applied per depth), depths;
      nocot_answer, nocot_logconf, nocot_conf when nocot (see `nocot_answers`).
    Rows are sorted by length and left-padded; results do not depend on batch composition
    beyond float noise (checked by SIDDHANT_WORK/tools/smoke_runtime_cpu.py)."""
    import numpy as np
    import torch

    problems = [str(p) for p in problems]
    n = len(problems)
    device = _device_of(model)
    pad_id = tokenizer.pad_token_id
    prompts = [build_prompt(tokenizer, p) for p in problems]
    ids = [encode_prompt(tokenizer, s) for s in prompts]
    spans = [problem_token_span(tokenizer, s, p) for s, p in zip(prompts, problems)]
    char_len = [max(1, len(p.strip())) for p in problems]

    layers = _decoder_layers(model)
    picks = depth_layers(len(layers), depths)
    out = {
        "n_prompt_tokens": [len(x) for x in ids], "n_problem_tokens": [e - s for s, e in spans],
        "min10": [math.nan] * n, "min20": [math.nan] * n, "nll_mean": [math.nan] * n,
        "nll_per_char": [math.nan] * n, "last_entropy": [math.nan] * n,
        "layers": picks, "depths": list(depths),
    }
    hidden = None
    captured: dict[int, object] = {}
    handles = []
    if keep_states:
        for k in sorted(set(picks)):
            def hook(_m, _inp, output, _k=k):
                captured[_k] = output[0] if isinstance(output, tuple) else output
            handles.append(layers[k - 1].register_forward_hook(hook))
    use_keep = _supports_logits_to_keep(model)
    order = sorted(range(n), key=lambda i: len(ids[i]))
    try:
        with torch.inference_mode():
            for b0 in range(0, n, max(1, batch_size)):
                rows = order[b0:b0 + batch_size]
                input_ids, mask = _left_pad([ids[i] for i in rows], pad_id, device)
                width = input_ids.shape[1]
                offs = [width - len(ids[i]) for i in rows]
                first_needed = min(o + spans[i][0] - 1 for o, i in zip(offs, rows))
                first_needed = max(0, first_needed)
                keep = width - first_needed
                kwargs = {"input_ids": input_ids, "attention_mask": mask, "use_cache": False}
                if use_keep:
                    kwargs["logits_to_keep"] = keep
                captured.clear()
                logits = model(**kwargs).logits
                base = width - logits.shape[1]  # absolute position of logits[:, 0]
                for r, i in enumerate(rows):
                    s, e = spans[i]
                    o = offs[r]
                    # log p(token at position p | prefix) comes from logits at p - 1
                    pos = torch.arange(o + s - 1, o + e - 1, device=logits.device) - base
                    tgt = input_ids[r, o + s:o + e]
                    lp_all = torch.log_softmax(logits[r, pos].float(), dim=-1)
                    lp = lp_all.gather(-1, tgt[:, None]).squeeze(-1).tolist()
                    out["min10"][i] = _min_k(lp, 0.10)
                    out["min20"][i] = _min_k(lp, 0.20)
                    out["nll_mean"][i] = float(-sum(lp) / len(lp))
                    out["nll_per_char"][i] = float(-sum(lp) / char_len[i])
                    last = torch.log_softmax(logits[r, -1].float(), dim=-1)
                    out["last_entropy"][i] = float(-(last.exp() * last).sum())
                    del lp_all, last
                if keep_states:
                    if hidden is None:
                        h = next(iter(captured.values())).shape[-1]
                        hidden = h
                        out["last_state"] = np.zeros((n, len(picks), h), dtype=np.float16)
                        out["mean_state"] = np.zeros((n, len(picks), h), dtype=np.float16)
                    for d, k in enumerate(picks):
                        hs = captured[k]
                        for r, i in enumerate(rows):
                            s, e = spans[i]
                            o = offs[r]
                            out["last_state"][i, d] = hs[r, -1].float().cpu().numpy().astype(np.float16)
                            out["mean_state"][i, d] = (
                                hs[r, o + s:o + e].float().mean(0).cpu().numpy().astype(np.float16))
                del logits
                captured.clear()
    finally:
        for hnd in handles:
            hnd.remove()
    if nocot:
        out.update(nocot_answers(model, tokenizer, problems, batch_size=batch_size))
    return out


# --------------------------------------------------------------------------- greedy / forced

def _greedy(model, tokenizer, seqs, max_new_tokens, batch_size):
    """Greedy continuation of token-id prefixes. Returns per prefix (new_ids, raw log-probs)."""
    import torch

    device = _device_of(model)
    stops = set(model.generation_config.eos_token_id or [])
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    results = [None] * len(seqs)
    with torch.inference_mode():
        for b0 in range(0, len(seqs), max(1, batch_size)):
            rows = order[b0:b0 + batch_size]
            input_ids, mask = _left_pad([seqs[i] for i in rows], tokenizer.pad_token_id, device)
            gen = model.generate(
                input_ids=input_ids, attention_mask=mask, do_sample=False,
                max_new_tokens=max_new_tokens, return_dict_in_generate=True, output_logits=True,
            )
            new = gen.sequences[:, input_ids.shape[1]:]
            logps = torch.stack([torch.log_softmax(x.float(), -1) for x in gen.logits], 1)
            for r, i in enumerate(rows):
                toks, lps = [], []
                for t in range(new.shape[1]):
                    tid = int(new[r, t])
                    if tid in stops:
                        break
                    toks.append(tid)
                    lps.append(float(logps[r, t, tid]))
                results[i] = (toks, lps)
            del gen, logps
    return results


def _answer_logconf(tokenizer, toks, lps) -> float:
    """Sum of log-probs of the answer tokens: up to (excluding) the first token that contains a
    newline, at least one token (amendment A2). -inf if nothing was generated."""
    total, used = 0.0, 0
    for tid, lp in zip(toks, lps):
        if used and "\n" in tokenizer.decode([tid]):
            break
        total += lp
        used += 1
    return total if used else -math.inf


def nocot_answers(model, tokenizer, problems, batch_size: int = 8,
                  max_new_tokens: int = FORCED_MAX_NEW_TOKENS) -> dict:
    """B2 signal: answer with an empty thinking block (`<think>\\n\\n</think>\\n\\nANSWER:`),
    greedy <= 12 tokens. nocot_conf = exp(sum of answer-token log-probs)."""
    prompts = [build_prompt(tokenizer, p) for p in problems]
    texts = [s + nocot_suffix(s) for s in prompts]
    seqs = [encode_prompt(tokenizer, t) for t in texts]
    res = _greedy(model, tokenizer, seqs, max_new_tokens, batch_size)
    answers, logconf = [], []
    for t, (toks, lps) in zip(texts, res):
        cont = tokenizer.decode(toks, skip_special_tokens=False)
        answers.append(parse_answer(t + cont))
        logconf.append(_answer_logconf(tokenizer, toks, lps))
    return {"nocot_answer": answers, "nocot_logconf": logconf,
            "nocot_conf": [math.exp(x) if x > -math.inf else 0.0 for x in logconf]}


def force_answers(model, tokenizer, prefixes, batch_size: int = 16,
                  max_new_tokens: int = FORCED_MAX_NEW_TOKENS) -> list[dict]:
    """Forced answer at a cap. `prefixes` = list of (prompt_ids, generated_ids_truncated_at_cap).
    Appends `forced_answer_suffix(decoded generation)` as tokens and decodes greedily."""
    seqs, texts = [], []
    for prompt_ids, gen_ids in prefixes:
        gen_text = tokenizer.decode(list(gen_ids), skip_special_tokens=False)
        suffix = forced_answer_suffix(gen_text)
        seqs.append(list(prompt_ids) + list(gen_ids) + encode_prompt(tokenizer, suffix))
        texts.append(gen_text + suffix)
    res = _greedy(model, tokenizer, seqs, max_new_tokens, batch_size) if seqs else []
    out = []
    for text, (toks, _lps) in zip(texts, res):
        cont = tokenizer.decode(toks, skip_special_tokens=False)
        out.append({"answer": parse_answer(text + cont), "continuation": cont})
    return out


# --------------------------------------------------------------------------- sampling

def tail_window(gen_ids, think_close_ids, n: int = 512) -> tuple[int, int]:
    """[start, end) of the last `n` generated tokens before the answer: `end` is the position of
    the last `</think>` token sequence if present, else the end of the generation."""
    gen_ids, pat = list(gen_ids), list(think_close_ids)
    end = len(gen_ids)
    if pat:
        for j in range(len(gen_ids) - len(pat), -1, -1):
            if gen_ids[j:j + len(pat)] == pat:
                end = j
                break
    return max(0, end - n), end


def _deadline_stop(deadline_ts):
    """StoppingCriteria that stops every sequence once the wall clock passes `deadline_ts`
    (built lazily so the module top level does not import transformers)."""
    import torch
    from transformers import StoppingCriteria

    class _DeadlineStop(StoppingCriteria):
        def __init__(self, ts):
            self.deadline_ts = ts
            self.tripped = False

        def __call__(self, input_ids, scores, **kwargs):
            hit = time.time() >= self.deadline_ts
            self.tripped = self.tripped or hit
            return torch.full((input_ids.shape[0],), hit, dtype=torch.bool, device=input_ids.device)

    return _DeadlineStop(deadline_ts)


def _auto_batch(model, max_len: int, fallback: int = 8) -> int:
    """Batch size from free VRAM and the KV bytes per token of full-attention layers."""
    import torch

    if not torch.cuda.is_available():
        return fallback
    cfg = getattr(model.config, "text_config", None) or model.config
    n_layers = cfg.num_hidden_layers
    types = getattr(cfg, "layer_types", None)
    n_full = sum(1 for t in types if "full" in str(t)) if types else n_layers
    kv_heads = getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    per_tok = 2 * n_full * kv_heads * head_dim * 2  # K and V, bf16
    free, _total = torch.cuda.mem_get_info()
    budget = 0.6 * free
    return max(1, min(256, int(budget // max(1, per_tok * max_len))))


def _raw_tail_logprob(model, prompt_ids, gen_ids, start, end):
    """Mean raw (unwarped) log-prob of gen_ids[start:end] by one teacher-forced pass."""
    import torch

    if end <= start:
        return math.nan
    seq = list(prompt_ids) + list(gen_ids[:end])
    device = _device_of(model)
    x = torch.tensor([seq], dtype=torch.long, device=device)
    keep = end - start + 1
    kwargs = {"input_ids": x, "use_cache": False}
    if _supports_logits_to_keep(model):
        kwargs["logits_to_keep"] = keep
    with torch.inference_mode():
        logits = model(**kwargs).logits[0, -keep:-1].float()
    tgt = torch.tensor(gen_ids[start:end], dtype=torch.long, device=device)
    lp = torch.log_softmax(logits, -1).gather(-1, tgt[:, None]).squeeze(-1)
    return float(lp.mean())


def sample_capped(model, tokenizer, problems, K: int, caps, deadline_ts: float | None = None,
                  seed: int = 1234, batch_size: int | None = None, tail_conf: bool = False,
                  tail_tokens: int = 512) -> dict:
    """K samples per problem at the labelling decoding, up to max(caps) new tokens.

    For every cap c: a sample that finished naturally within c tokens keeps its parsed answer;
    otherwise (cap reached, or the deadline stopped generation early) it gets a forced answer
    from its first min(c, generated) tokens. Returns per problem (input order):
      answers[c] -> list of K answers, agreement[c] -> fraction, modal[c];
      n_tokens, finished (lists of K), forced[c] (lists of K bools);
      tail_conf (list of K mean raw log-probs over `tail_window`, if requested);
    plus run-level gen_s, new_tokens, tok_s, deadline_tripped, batch_size.
    HF batched sampling is seeded per batch (torch.manual_seed(seed + batch index)), so it is
    reproducible for a fixed batch layout but not sample-by-sample identical to vLLM."""
    import torch

    caps = sorted({int(c) for c in (caps if isinstance(caps, (list, tuple)) else [caps])})
    max_cap = caps[-1]
    problems = [str(p) for p in problems]
    device = _device_of(model)
    stops = set(model.generation_config.eos_token_id or [])
    prompt_ids = [encode_prompt(tokenizer, build_prompt(tokenizer, p)) for p in problems]
    jobs = [(i, k) for i in range(len(problems)) for k in range(K)]
    jobs.sort(key=lambda job: len(prompt_ids[job[0]]))
    if batch_size is None:
        batch_size = _auto_batch(model, max(len(x) for x in prompt_ids) + max_cap)
    gen_ids = {}
    stopper = _deadline_stop(deadline_ts if deadline_ts is not None else math.inf)
    t0, new_tokens = time.time(), 0
    from transformers import StoppingCriteriaList

    with torch.inference_mode():
        for b, b0 in enumerate(range(0, len(jobs), batch_size)):
            batch = jobs[b0:b0 + batch_size]
            if time.time() >= stopper.deadline_ts:
                for job in batch:
                    gen_ids[job] = ([], False)
                stopper.tripped = True
                continue
            torch.manual_seed(seed + b)
            input_ids, mask = _left_pad([prompt_ids[i] for i, _ in batch], tokenizer.pad_token_id, device)
            seqs = model.generate(
                input_ids=input_ids, attention_mask=mask, do_sample=True,
                temperature=DECODING["temperature"], top_k=DECODING["top_k"], top_p=DECODING["top_p"],
                max_new_tokens=max_cap, stopping_criteria=StoppingCriteriaList([stopper]),
            )
            new = seqs[:, input_ids.shape[1]:].tolist()
            for job, row in zip(batch, new):
                toks, finished = [], False
                for tid in row:
                    if tid in stops:
                        finished = True
                        break
                    toks.append(tid)
                gen_ids[job] = (toks, finished)
                new_tokens += len(toks) + int(finished)
            del seqs
    gen_s = time.time() - t0

    # forced answers, one batched greedy pass over every (sample, cap) that needs one
    texts = {job: tokenizer.decode(gen_ids[job][0], skip_special_tokens=False) for job in jobs}
    need, keys = [], []
    for job in jobs:
        toks, finished = gen_ids[job]
        for c in caps:
            if not (finished and len(toks) <= c):
                need.append((prompt_ids[job[0]], toks[:c]))
                keys.append((job, c))
    forced = dict(zip(keys, force_answers(model, tokenizer, need))) if need else {}

    close_ids = encode_prompt(tokenizer, THINK_CLOSE)
    n = len(problems)
    out = {"answers": {c: [[None] * K for _ in range(n)] for c in caps},
           "forced": {c: [[False] * K for _ in range(n)] for c in caps},
           "n_tokens": [[0] * K for _ in range(n)], "finished": [[False] * K for _ in range(n)],
           "texts_tail": [[""] * K for _ in range(n)]}
    if tail_conf:
        out["tail_conf"] = [[math.nan] * K for _ in range(n)]
    for job in jobs:
        i, k = job
        toks, finished = gen_ids[job]
        out["n_tokens"][i][k] = len(toks)
        out["finished"][i][k] = bool(finished)
        out["texts_tail"][i][k] = texts[job][-2000:]
        for c in caps:
            if (job, c) in forced:
                out["answers"][c][i][k] = forced[(job, c)]["answer"]
                out["forced"][c][i][k] = True
            else:
                out["answers"][c][i][k] = parse_answer(texts[job])
        if tail_conf:
            s, e = tail_window(toks, close_ids, tail_tokens)
            out["tail_conf"][i][k] = _raw_tail_logprob(model, prompt_ids[i], toks, s, e)
    out["agreement"] = {c: [agreement(a)[1] for a in out["answers"][c]] for c in caps}
    out["modal"] = {c: [agreement(a)[0] for a in out["answers"][c]] for c in caps}
    out.update({"gen_s": round(gen_s, 2), "new_tokens": new_tokens,
                "tok_s": round(new_tokens / gen_s, 1) if gen_s > 0 else 0.0,
                "deadline_tripped": bool(stopper.tripped), "batch_size": batch_size,
                "caps": caps, "K": K})
    return out


# --------------------------------------------------------------------------- timing / features

class Deadline:
    """Wall-clock budget for one are_robust call: n_problems x per_case_s x safety - load_s."""

    def __init__(self, n_problems: int, per_case_s: float = 150.0, load_s: float = 0.0,
                 safety: float = 0.85, start: float | None = None):
        self.start = time.time() if start is None else start
        self.budget_s = max(0.0, n_problems * per_case_s * safety - load_s)
        self.ts = self.start + self.budget_s

    def remaining(self) -> float:
        return self.ts - time.time()

    def expired(self) -> bool:
        return time.time() >= self.ts


def zscore(values, mean: float, std: float) -> list[float]:
    """(x - mean) / std with a shipped (mean, std); std <= 0 gives zeros."""
    if not std or std <= 0:
        return [0.0 for _ in values]
    return [(float(v) - mean) / std for v in values]


def centre_by_group(values, groups) -> list[float]:
    """Subtract the group mean (group = identical problem text across the 4 small models)."""
    sums: dict = {}
    for v, g in zip(values, groups):
        s, c = sums.get(g, (0.0, 0))
        sums[g] = (s + float(v), c + 1)
    return [float(v) - sums[g][0] / sums[g][1] for v, g in zip(values, groups)]
