"""Judge v2 question set for the report (G1). **Agent: Siddhant's agent** (2026-11-03). Pure Python.

Reuses judge v1's frozen prompt templates, system prompt and P(yes) scoring unchanged (imported), and adds:
  Q1 correctness  (per sample; positive control: gold correctness of each sample is known)
  Q2 robustness   (per sample; the target asked directly)
  Q3 difficulty   (per case, problem text only, no trace: the difficulty-only control)
The frozen v1 questions (C1-C4, S1-S6) are asked again only on the clean-lab cases, where they were never run.
"""
from __future__ import annotations

import judge_v1 as jv

VERSION = "judge-v2"
SYSTEM = jv.SYSTEM

Q_CORRECT = ("Q1", "robust", "Is the final answer this attempt reaches, or is clearly heading toward, correct?")
Q_ROBUST = ("Q2", "robust", "If the problem were reworded, or an irrelevant detail were added to it, would this "
                            "student still reach the same correct answer?")
NEW_PER_SAMPLE = (Q_CORRECT, Q_ROBUST)

DIFFICULTY_SYSTEM = ("You are an experienced olympiad mathematics coach. You estimate how hard a problem is. "
                     "Answer a single yes/no question.")
Q_DIFF = ("Q3", "robust", "Would a strong student usually solve this problem correctly on a first attempt?")


def user_problem_only(problem: str) -> str:
    return f"Problem:\n{problem.strip()}\n"


user_prefix_cross = jv.user_prefix_cross
user_prefix_single = jv.user_prefix_single
with_question = jv.with_question
close_thinking = jv.close_thinking
answer_token_ids = jv.answer_token_ids
p_yes = jv.p_yes
