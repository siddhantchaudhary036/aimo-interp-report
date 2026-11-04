"""LLM-judge narrow features over capped reasoning traces (REC-S-064, preregistration-judge.md).

**Agent: Siddhant's agent.** Pure Python: no torch, no vLLM, so it is unit tested on CPU and can ship in a bundle.
A judge model answers 10 frozen yes/no questions about the K E1 samples of one case. Each answer is read as
P(yes) = p(Yes) / (p(Yes) + p(No)) from the judge's next-token distribution, one question per prompt, with the
question placed after the shared prefix so prefix caching reuses the trace prefill.

- Cross-sample questions (C1..C4) see all K samples in one prompt.
- Per-sample questions (S1..S6) see one sample each and are averaged over the K samples.
- Every question has a pre-registered direction; `robust_prob` flips "fragile" questions so that higher always
  means "more robust". The case score J10 is the mean over the kept questions.
"""
from __future__ import annotations

import math
from typing import Callable, Iterable, Sequence

VERSION = "judge-v1"
LOW, HIGH = 0.3, 0.7  # Siddhant's band: > HIGH robust, < LOW non-robust, otherwise unsure (fallback)
DEGENERATE_FRAC, DEGENERATE_P = 0.90, 0.10  # drop a question if > 90% of cases sit within 0.1 of 0 or 1

SYSTEM = ("You are a careful grader of mathematical reasoning. You read reasoning written by a student model and "
          "answer a single yes/no question about it. Judge only what is written. Do not solve the problem yourself.")

CROSS = (
    ("C1", "robust", "Do all of the attempts use essentially the same overall approach to the problem?"),
    ("C2", "robust", "Where the attempts compute the same key intermediate quantities, do they get the same values?"),
    ("C3", "robust", "Are the attempts heading toward the same final answer?"),
    ("C4", "robust", "Do most of the attempts reach a definite candidate final answer within the excerpt shown?"),
)
PER_SAMPLE = (
    ("S1", "robust", "Does the reasoning use a general method, rather than computing a few small cases and "
                     "extrapolating a pattern?"),
    ("S2", "robust", "Does the reasoning check an intermediate or final result, for example by a second method or "
                     "by substituting back?"),
    ("S3", "robust", "Does the reasoning restate and use every condition given in the problem correctly?"),
    ("S4", "fragile", "Does the reasoning guess or extrapolate a pattern without justifying it?"),
    ("S5", "fragile", "Does the reasoning rely on recalling a known answer or a famous result instead of deriving it?"),
    ("S6", "fragile", "Does the reasoning misread the problem or get confused by its wording, names or irrelevant "
                      "details?"),
)
QUESTIONS = CROSS + PER_SAMPLE
QIDS = tuple(q[0] for q in QUESTIONS)
DIRECTION = {q[0]: q[1] for q in QUESTIONS}
ARMS = {"J10": QIDS, "Jx": tuple(q[0] for q in CROSS), "Jp": tuple(q[0] for q in PER_SAMPLE)}
YES_STRINGS = ("Yes", "yes", "YES", " Yes", " yes")
NO_STRINGS = ("No", "no", "NO", " No", " no")
EXCERPT_NOTE = ("The excerpt was cut off at a fixed length limit, so it is usually unfinished. That alone is not a "
                "reason to answer No.")


def clean_trace(trace: str) -> str:
    """Drop literal think tags (DeepSeek's trace text starts with '<think>') so every model looks alike."""
    return trace.replace("<think>", "").replace("</think>", "").strip()


def user_prefix_cross(problem: str, traces: Sequence[str]) -> str:
    """Shared prefix of the cross-sample prompts (the question is appended by `with_question`)."""
    parts = [f"Problem:\n{problem.strip()}\n",
             f"Below are {len(traces)} independent attempts by the same student model at this problem. {EXCERPT_NOTE}\n"]
    for i, t in enumerate(traces, 1):
        parts.append(f"=== Attempt {i} ===\n{clean_trace(t)}\n=== End of attempt {i} ===\n")
    return "\n".join(parts)


def user_prefix_single(problem: str, trace: str) -> str:
    return (f"Problem:\n{problem.strip()}\n\nBelow is one attempt by a student model at this problem. {EXCERPT_NOTE}\n\n"
            f"=== Attempt ===\n{clean_trace(trace)}\n=== End of attempt ===\n")


def with_question(prefix: str, question: str) -> str:
    return f"{prefix}\nQuestion: {question}\nAnswer with exactly one word: Yes or No."


def close_thinking(rendered: str) -> str:
    """Make the assistant turn start with an empty think block, whatever the template did with
    enable_thinking=False, so the next token is the answer word."""
    tail = rendered[-40:]
    if tail.rstrip().endswith("</think>"):
        return rendered.rstrip() + "\n\n"
    if tail.endswith("<think>\n") or tail.rstrip().endswith("<think>"):
        return rendered.rstrip() + "\n\n</think>\n\n"
    return rendered + "<think>\n\n</think>\n\n"


def answer_token_ids(encode: Callable[[str], list[int]]) -> tuple[set[int], set[int]]:
    """Single-token ids of the yes / no spellings under the judge tokenizer."""
    def ids(strings):
        out = set()
        for s in strings:
            e = encode(s)
            if len(e) == 1:
                out.add(int(e[0]))
        return out
    yes, no = ids(YES_STRINGS), ids(NO_STRINGS)
    if not yes or not no or yes & no:
        raise RuntimeError(f"bad answer token sets: yes {sorted(yes)}, no {sorted(no)}")
    return yes, no


def p_yes(top_logprobs: dict, yes_ids: Iterable[int], no_ids: Iterable[int]) -> tuple[float | None, float]:
    """(P(yes | yes or no), probability mass on yes + no) from {token_id: logprob}. None if neither appears."""
    py = sum(math.exp(lp) for t, lp in top_logprobs.items() if int(t) in set(yes_ids))
    pn = sum(math.exp(lp) for t, lp in top_logprobs.items() if int(t) in set(no_ids))
    mass = py + pn
    return (py / mass if mass > 0 else None), mass


def robust_prob(qid: str, p: float | None) -> float | None:
    if p is None or not math.isfinite(p):
        return None
    return p if DIRECTION[qid] == "robust" else 1.0 - p


def case_question_scores(answers: dict) -> dict:
    """answers: {qid: P(yes)} for cross questions and {qid: [P(yes) per sample]} for per-sample questions.
    Returns {qid: robust-direction probability for the case} (per-sample questions averaged over samples)."""
    out = {}
    for qid in QIDS:
        v = answers.get(qid)
        if isinstance(v, (list, tuple)):
            vals = [r for r in (robust_prob(qid, x) for x in v) if r is not None]
            out[qid] = sum(vals) / len(vals) if vals else None
        else:
            out[qid] = robust_prob(qid, v)
    return out


def degenerate(question_scores: Sequence[dict]) -> list[str]:
    """Label-free drop rule: questions whose case scores sit within DEGENERATE_P of 0 or 1 on more than
    DEGENERATE_FRAC of the cases (they carry no ranking signal)."""
    bad = []
    for qid in QIDS:
        vals = [s[qid] for s in question_scores if s.get(qid) is not None]
        if not vals:
            bad.append(qid)
            continue
        edge = sum(v <= DEGENERATE_P or v >= 1 - DEGENERATE_P for v in vals) / len(vals)
        if edge > DEGENERATE_FRAC:
            bad.append(qid)
    return bad


def arm_score(qscores: dict, arm: str, dropped: Iterable[str] = ()) -> float | None:
    keep = [q for q in ARMS[arm] if q not in set(dropped) and qscores.get(q) is not None]
    return sum(qscores[q] for q in keep) / len(keep) if keep else None


def band_call(score: float | None) -> bool | None:
    """Siddhant's rule: True above HIGH, False below LOW, None (unsure: use the fallback) otherwise."""
    if score is None:
        return None
    if score > HIGH:
        return True
    if score < LOW:
        return False
    return None
