"""Teacher-forced residual states at fixed reasoning positions (small-v4 Phase 2; REC-S-059). **Agent: Siddhant's agent**.

Top level is stdlib only; torch / numpy are imported inside the functions, so the module can be shipped
in the v4 bundle unchanged and imported anywhere. Uses the eval HF stack (`runtime.load_model`, bf16) so
train-time states and bundle-time states come from the same code (02-evaluation-discipline rule 9).

For one sample = (prompt ids, generated ids), the sequence prompt + gen[:max(GEN_POSITIONS)] is run once
(use_cache=False, logits_to_keep=1). Forward hooks on the decoder blocks chosen by `runtime.depth_layers`
capture the residual stream after those blocks, and we keep the vectors at
    position 0  -> the last prompt token (the model has read the problem, nothing generated), and
    position p  -> the p-th generated token (p in GEN_POSITIONS),
i.e. absolute indices n_prompt - 1 and n_prompt + p - 1. A sample shorter than p uses its last token and
is flagged in `valid`. Rows are left-padded; causal attention makes each row independent of its
batch-mates up to float noise (tested on CPU).
"""
from __future__ import annotations

POSITIONS = (0, 256, 512, 1024)       # 0 = prompt end; others = number of generated tokens read
DEPTHS = (0.40, 0.50, 0.60)


def absolute_indices(n_prompt: int, n_gen: int, positions=POSITIONS) -> tuple[list[int], list[bool]]:
    """Absolute token indices of the kept states in prompt + gen[:max(positions)], and validity flags."""
    n_gen_used = min(int(n_gen), max(positions))
    idx, ok = [], []
    for p in positions:
        if p == 0:
            idx.append(int(n_prompt) - 1)
            ok.append(True)
        else:
            q = min(int(p), n_gen_used)
            idx.append(int(n_prompt) + max(q, 1) - 1 if n_gen_used > 0 else int(n_prompt) - 1)
            ok.append(int(n_gen) >= int(p))
    return idx, ok


def extract(model, items, depths=DEPTHS, positions=POSITIONS, batch_size: int = 8, pad_id: int = 0):
    """items: list of (prompt_ids, gen_ids). Returns dict(states fp16 [n, P, D, H], valid bool [n, P],
    layers [D], n_prompt [n], n_gen_used [n])."""
    import numpy as np
    import torch

    try:  # bundle layout
        import aimo_v1_runtime as rt
    except ImportError:  # repo layout
        import runtime as rt

    layers = rt._decoder_layers(model)
    picks = rt.depth_layers(len(layers), depths)
    device = rt._device_of(model)
    gmax = max(positions)
    seqs, meta = [], []
    for prompt_ids, gen_ids in items:
        g = list(gen_ids)[:gmax]
        seqs.append(list(prompt_ids) + g)
        idx, ok = absolute_indices(len(prompt_ids), len(gen_ids), positions)
        meta.append((idx, ok, len(prompt_ids), len(g)))
    n = len(seqs)
    out = None
    valid = np.zeros((n, len(positions)), dtype=bool)
    captured: dict = {}
    handles = []
    for k in sorted(set(picks)):
        def hook(_m, _inp, output, _k=k):
            captured[_k] = output[0] if isinstance(output, tuple) else output
        handles.append(layers[k - 1].register_forward_hook(hook))
    use_keep = rt._supports_logits_to_keep(model)
    order = sorted(range(n), key=lambda i: len(seqs[i]))
    try:
        with torch.inference_mode():
            for b0 in range(0, n, max(1, int(batch_size))):
                rows = order[b0:b0 + batch_size]
                input_ids, mask = rt._left_pad([seqs[i] for i in rows], pad_id, device)
                width = input_ids.shape[1]
                kwargs = {"input_ids": input_ids, "attention_mask": mask, "use_cache": False}
                if use_keep:
                    kwargs["logits_to_keep"] = 1
                captured.clear()
                model(**kwargs)
                if out is None:
                    h = next(iter(captured.values())).shape[-1]
                    out = np.zeros((n, len(positions), len(picks), h), dtype=np.float16)
                for r, i in enumerate(rows):
                    off = width - len(seqs[i])
                    idx = torch.tensor([off + j for j in meta[i][0]], device=input_ids.device)
                    for d, k in enumerate(picks):
                        out[i, :, d] = captured[k][r].index_select(0, idx).float().cpu().numpy().astype(np.float16)
                    valid[i] = meta[i][1]
                captured.clear()
    finally:
        for hnd in handles:
            hnd.remove()
    if out is None:
        out = np.zeros((0, len(positions), len(picks), 1), dtype=np.float16)
    return {"states": out, "valid": valid, "layers": list(picks), "depths": list(depths),
            "positions": list(positions), "n_prompt": [m[2] for m in meta], "n_gen_used": [m[3] for m in meta]}
