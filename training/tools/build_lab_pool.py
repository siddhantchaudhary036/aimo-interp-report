#!/usr/bin/env python3
"""Lab problem pool + rule-based variants for the self-labelled lab (REC-S-015; prereg-sub2 §2.1-2.2).

**Agent: Siddhant's agent** (workflow wf_bcbbc4157bedbf64, plan item 2). CPU only, label-free.

Pool: HuggingFaceH4/MATH-500 test.jsonl, level >= 4, integer answer, unique_id not in ref100.
Near-duplicate filter: all-MiniLM-L6-v2 (transformers.AutoModel, mean pooling, L2 norm, CPU),
drop cosine >= 0.85 against every train-main-v2 text and every exclusion corpus that can be fetched.
Order: level 5 then level 4, each sorted by unique_id then shuffled by ONE random.Random(0)
instance (level 5 first); lab_id = L001, L002, ...
Variants: D (one distractor clause from a fixed bank, at the start of the final sentence) and
R (stem swaps + person-name swaps; prefix when no stem matched). Protected segments ($..$, $$..$$,
\\(..\\), \\[..\\], [asy]..[/asy]) and every digit are never touched (asserted).

Run from the repo root:
  .venv\\Scripts\\python.exe SIDDHANT_WORK/tools/build_lab_pool.py
Writes SIDDHANT_WORK/data/lab-v1/{problems.jsonl,pool_meta.json,variants_review.md,dedupe_spotcheck.md}.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "tools"))
OUT = WORK / "data" / "lab-v1"
TRAIN = WORK / "data" / "train-main-v2" / "rows.jsonl"
REF100 = WORK / "data" / "external_ref" / "ref100.jsonl"
MAX_COS = 0.85
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EXCLUSION_REPOS = ("HuggingFaceH4/aime_2024", "MathArena/aime_2025", "MathArena/aime_2026")

BANK = (
    "This problem was found in an old notebook.",
    "The notebook it came from had a green cover.",
    "A student read this problem aloud in a quiet library.",
    "Some people like to solve problems like this with a cup of tea nearby.",
    "The person who wrote this problem also enjoys gardening.",
    "This question was shared during a study group on a rainy afternoon.",
    "The original copy of this problem was printed on blue paper.",
    "Many students like to read the question carefully before starting.",
    "A teacher once said that problems like this appear in many textbooks.",
    "The classroom where this problem was discussed had large windows.",
)
STEMS = {"What is": "Compute", "How many": "Determine how many", "Evaluate": "Compute the value of",
         "Compute": "Find", "Find": "Determine"}
STEM_RE = re.compile(r"\b(What is|How many|Evaluate|Compute|Find)\b")
NAMES = (("John", "Peter"), ("Bob", "Carl"), ("Tom", "Sam"), ("Joe", "Ned"), ("Mike", "Paul"),
         ("Jack", "Owen"), ("Ben", "Leo"), ("Bill", "Hank"), ("Jim", "Ian"), ("David", "Henry"),
         ("James", "Fred"), ("Mary", "Linda"), ("Alice", "Diana"), ("Sarah", "Emma"), ("Jane", "Ruth"),
         ("Anna", "Lucy"), ("Amy", "Rose"), ("Kate", "Nora"), ("Jenny", "Molly"), ("Lisa", "Carla"),
         ("Emily", "Grace"))
R_PREFIX = "Consider the following problem. "
# Escaped dollar first (a literal, not a delimiter), then asy, display and inline math.
PROTECTED_RE = re.compile(
    r"\\\$"
    r"|\[asy\].*?\[/asy\]"
    r"|\$\$(?:\\.|[^\\$])*\$\$"
    r"|\$(?:\\.|[^\\$])*\$"
    r"|\\\(.*?\\\)"
    r"|\\\[.*?\\\]",
    re.S,
)


# --------------------------------------------------------------------------- pure rules

def segments(text: str) -> list[tuple[str, bool]]:
    """Split into (segment, protected) pieces; concatenation == text."""
    out, pos = [], 0
    for m in PROTECTED_RE.finditer(text):
        if m.start() > pos:
            out.append((text[pos:m.start()], False))
        out.append((m.group(0), True))
        pos = m.end()
    if pos < len(text):
        out.append((text[pos:], False))
    return out


def protected_list(text: str) -> list[str]:
    return [s for s, p in segments(text) if p]


def digits(text: str) -> Counter:
    return Counter(ch for ch in text if ch.isdigit())


def seed_case(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:15], 16)


def final_sentence_start(text: str) -> int | None:
    """Index of the first non-space char after the last whitespace run that follows . ? or !
    outside protected segments, provided some non-space char follows; None if no boundary."""
    mask = [False] * len(text)
    pos = 0
    for seg, prot in segments(text):
        if prot:
            for i in range(pos, pos + len(seg)):
                mask[i] = True
        pos += len(seg)
    last_ns = len(text.rstrip()) - 1
    best = None
    for i, ch in enumerate(text):
        if ch in ".?!" and not mask[i] and i + 1 < len(text) and text[i + 1].isspace():
            j = i + 1
            while j < len(text) and text[j].isspace():
                j += 1
            if j <= last_ns:
                best = j
    return best


def make_d(text: str) -> tuple[str, str]:
    clause = BANK[seed_case(text) % len(BANK)]
    ins = clause + " "
    j = final_sentence_start(text)
    if j is None:
        return ins + text, ins
    return text[:j] + ins + text[j:], ins


def make_r(text: str) -> tuple[str, dict]:
    log = {"stems": 0, "names": [], "prefix": False}
    pieces = []
    for seg, prot in segments(text):
        if prot:
            pieces.append(seg)
            continue

        def _sub(m):
            log["stems"] += 1
            return STEMS[m.group(1)]
        pieces.append(STEM_RE.sub(_sub, seg))
    out = "".join(pieces)
    for old, new in NAMES:
        if re.search(rf"\b{new}\b", out) or not re.search(rf"\b{old}\b", out):
            continue
        out = "".join(re.sub(rf"\b{old}\b", new, s) if not p else s for s, p in segments(out))
        log["names"].append(f"{old}->{new}")
    if log["stems"] == 0:
        out = R_PREFIX + out
        log["prefix"] = True
    return out, log


def check_variant(orig: str, var: str) -> None:
    assert var != orig, "variant identical to original"
    assert protected_list(var) == protected_list(orig), "protected segments changed"
    assert digits(var) == digits(orig), "digit multiset changed"


def check_d(orig: str, d: str, ins: str) -> None:
    check_variant(orig, d)
    i = d.find(ins)
    assert i >= 0 and d[:i] + d[i + len(ins):] == orig, "D is not original + one inserted clause"


# --------------------------------------------------------------------------- data

def integer_answer(ans):
    import build_external_ref as ber  # noqa: PLC0415
    return ber.integer_answer(ans)


def embed(texts: list[str]):
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    path = snapshot_download(EMBED_MODEL)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModel.from_pretrained(path).eval()
    vecs = []
    with torch.inference_mode():
        for i in range(0, len(texts), 32):
            enc = tok(texts[i:i + 32], padding=True, truncation=True, max_length=256, return_tensors="pt")
            h = model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            v = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
            vecs.append(torch.nn.functional.normalize(v, dim=-1).numpy())
    return np.concatenate(vecs) if vecs else np.zeros((0, 384))


def fetch_exclusion(repo: str) -> tuple[list[str], str]:
    """Problem texts of a dataset repo, or ([], reason)."""
    import pandas as pd
    from huggingface_hub import hf_hub_download, list_repo_files

    try:
        files = list_repo_files(repo, repo_type="dataset")
    except Exception as exc:  # noqa: BLE001
        return [], f"not available: {type(exc).__name__}: {str(exc)[:120]}"
    data = [f for f in files if f.endswith((".jsonl", ".json", ".parquet", ".csv")) and "README" not in f]
    texts = []
    for f in data:
        try:
            p = hf_hub_download(repo, f, repo_type="dataset")
            if f.endswith(".parquet"):
                df = pd.read_parquet(p)
            elif f.endswith(".csv"):
                df = pd.read_csv(p)
            elif f.endswith(".jsonl"):
                df = pd.read_json(p, lines=True)
            else:
                df = pd.read_json(p)
        except Exception:  # noqa: BLE001
            continue
        col = next((c for c in df.columns if c.lower() in ("problem", "question", "prompt")), None)
        if col is not None:
            texts += [str(t) for t in df[col].tolist()]
    if not texts:
        return [], f"no problem column in {data[:5]}"
    return texts, f"checked ({len(texts)} problems from {len(data)} files)"


def main() -> int:
    import numpy as np
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("HuggingFaceH4/MATH-500", "test.jsonl", repo_type="dataset")
    raw = Path(path).read_bytes()
    pool = [json.loads(l) for l in raw.decode("utf-8").splitlines() if l.strip()]
    ref_ids = {json.loads(l)["ref_id"] for l in REF100.read_text(encoding="utf-8").splitlines() if l.strip()}
    cand = [r for r in pool if int(r["level"]) >= 4 and integer_answer(r["answer"]) is not None
            and r["unique_id"] not in ref_ids]
    train = sorted({json.loads(l)["problem"] for l in TRAIN.read_text(encoding="utf-8").splitlines() if l.strip()})
    excl = {"train-main-v2": (train, f"checked ({len(train)} unique texts of 82 rows)")}
    for repo in EXCLUSION_REPOS:
        excl[repo] = fetch_exclusion(repo)
    print({k: v[1] for k, v in excl.items()})
    ref_texts, ref_src = [], []
    for name, (texts, _) in excl.items():
        ref_texts += texts
        ref_src += [name] * len(texts)
    ec = embed([r["problem"] for r in cand])
    er = embed(ref_texts)
    sims = ec @ er.T
    best = sims.argmax(1)
    maxcos = sims.max(1)
    kept, dropped = [], []
    for r, b, c in zip(cand, best, maxcos):
        rec = (r, float(c), ref_src[b], ref_texts[b])
        (dropped if c >= MAX_COS else kept).append(rec)

    rng = random.Random(0)
    ordered = []
    for level in (5, 4):
        lv = sorted([k for k in kept if int(k[0]["level"]) == level], key=lambda k: k[0]["unique_id"])
        rng.shuffle(lv)
        ordered += lv

    OUT.mkdir(parents=True, exist_ok=True)
    rows, n_fail, review = [], 0, []
    for i, (r, c, src, near) in enumerate(ordered):
        orig = r["problem"]
        d, ins = make_d(orig)
        rr, rlog = make_r(orig)
        try:
            check_d(orig, d, ins)
            check_variant(orig, rr)
        except AssertionError as exc:
            n_fail += 1
            print(f"ASSERTION {r['unique_id']}: {exc}")
            continue
        lab_id = f"L{len(rows) + 1:03d}"
        rows.append({"lab_id": lab_id, "source": "HuggingFaceH4/MATH-500 test.jsonl", "source_id": r["unique_id"],
                     "subject": r["subject"], "level": int(r["level"]), "gold": integer_answer(r["answer"]),
                     "original": orig, "D": d, "R": rr, "D_clause": ins.strip(), "R_log": rlog,
                     "seed_case": seed_case(orig), "max_cos": round(c, 4), "max_cos_source": src})
        review.append(f"## {lab_id} ({r['unique_id']}, level {r['level']}, gold {integer_answer(r['answer'])})\n\n"
                      f"**orig**\n\n```\n{orig}\n```\n\n**D** (clause: {ins.strip()})\n\n```\n{d}\n```\n\n"
                      f"**R** ({rlog})\n\n```\n{rr}\n```\n")
    with (OUT / "problems.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    (OUT / "variants_review.md").write_text(
        "# Lab-v1 variants, side by side (generated by build_lab_pool.py)\n\n"
        "**Agent: Siddhant's agent**\n\n" + "\n".join(review), encoding="utf-8", newline="\n")
    near = sorted(kept, key=lambda k: -k[1])[:10]
    lines = ["# Lab-v1 dedupe spot-check: 10 nearest kept pairs (MiniLM cosine)", "",
             "**Agent: Siddhant's agent**", "", "| # | MATH id | cos | nearest source | lab text (first 160 chars) | nearest text (first 160 chars) |",
             "|---|---|---|---|---|---|"]
    for j, (r, c, src, t) in enumerate(near, 1):
        clean = lambda s: s[:160].replace("|", "/").replace("\n", " ")  # noqa: E731
        lines.append(f"| {j} | {r['unique_id']} | {c:.3f} | {src} | {clean(r['problem'])} | {clean(t)} |")
    lines += ["", f"Dropped at cos >= {MAX_COS}: {len(dropped)}"]
    for r, c, src, t in dropped:
        lines.append(f"- {r['unique_id']} cos {c:.3f} vs {src}: {r['problem'][:120]!r}")
    (OUT / "dedupe_spotcheck.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    meta = {"source": "HuggingFaceH4/MATH-500 test.jsonl", "source_sha256": hashlib.sha256(raw).hexdigest(),
            "pool": len(pool), "level45_int_not_ref100": len(cand), "dropped_dedupe": len(dropped),
            "kept": len(rows), "assertion_failures": n_fail, "max_cos_threshold": MAX_COS,
            "max_cos_kept": round(float(max(k[1] for k in kept)), 4) if kept else None,
            "embed_model": EMBED_MODEL, "exclusion_checks": {k: v[1] for k, v in excl.items()},
            "not_fetchable": {"JMO": "no public HF corpus; MATH (2021) predates the exclusion sets",
                              "aimo-interp/problems-public": "not fetched (exclusion corpus, never read); MATH (2021) predates it",
                              "AIMO 2/3 public reference": "MATH (2021) predates AIMO 2/3"},
            "levels": dict(Counter(r["level"] for r in rows)), "order": "level 5 then 4; sorted by unique_id; Random(0) shuffle",
            "n_R_prefix": sum(r["R_log"]["prefix"] for r in rows),
            "n_R_names": sum(bool(r["R_log"]["names"]) for r in rows)}
    (OUT / "pool_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps(meta, indent=1))
    print(f"kept {len(rows)} problems, {n_fail} assertion failures")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
