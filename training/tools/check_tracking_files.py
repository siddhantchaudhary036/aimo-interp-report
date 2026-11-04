"""Lint Siddhant's experiment-tracking trio and the docs that point at it.

Standard library only. Checks that AGENT_NOTES/SIDDHANT_AGENT/{to-try,tried,results}.md follow
the layout in STEERING/05-EXPERIMENT-TRACKING.md (the session-brief and notes-freshness hooks
parse that layout), that the templates in .kiro/templates/ match it, and that no agent-facing
doc still points at the retired status file.

Usage (from the repo root, getting-started/):

    uv run --no-project python SIDDHANT_WORK/tools/check_tracking_files.py            # trio + absence
    uv run --no-project python SIDDHANT_WORK/tools/check_tracking_files.py --only to-try
    uv run --no-project python SIDDHANT_WORK/tools/check_tracking_files.py --templates
    uv run --no-project python SIDDHANT_WORK/tools/check_tracking_files.py --stale-refs --hook-prompt
    uv run --no-project python SIDDHANT_WORK/tools/check_tracking_files.py --log
    uv run --no-project python SIDDHANT_WORK/tools/check_tracking_files.py --all

Prints "- <file>: <problem>" for each failure and exits 1 if there are any. Otherwise prints
one OK line per check and exits 0.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NOTES = REPO / "AGENT_NOTES" / "SIDDHANT_AGENT"
TEMPLATES = REPO / ".kiro" / "templates"
STEERING_05 = REPO / "STEERING" / "05-EXPERIMENT-TRACKING.md"
PARENT_HOOK = REPO.parent / ".kiro" / "hooks" / "experiment-tracking.json"
REPO_HOOK = REPO / ".kiro" / "hooks" / "experiment-tracking.json"

AGENT_LINE = "**Agent: Siddhant's agent**"
RETIRED_STATUS = "01-CURRENT-STATUS.md"  # retired 2026-10-09; must stay absent

QUEUE_HEADER = [
    "Rank", "ID", "Recipe", "Step", "Status", "Labels needed", "Same-problem",
    "Training cost", "Eval cost per case",
]
TO_TRY_H2 = [
    "Plan of record", "Ranked queue", "Open questions and blockers", "Recipe template",
    "Recipes", "Rejected", "Do not do",
]
RECIPE_FIELDS = [
    "Status", "Priority", "Category", "Synthesis", "Plan step", "Parent", "Hypothesis", "Recipe",
    "Code location", "Models", "Labels needed", "Eval fit", "Cost", "Pre-registration",
    "Validation", "Risks", "Success / kill criterion", "Sources", "Depends on",
]
TRIED_FIELDS = [
    "Runs", "First run / last run", "What we did", "Outcome", "Verdict", "What we learned",
    "Follow-ups",
]
VERDICTS = ("KEEP", "ITERATE", "DROP", "BLOCKED")
RESULTS_ROWS = (
    "Grouped CV, within-problem (primary)",
    "Best control (floor), WPA",
    "Final-nomination candidates",
)
LOG_HEADING = "## 2026-10-09 — Experiment tracking and research synthesis"
OLD_LOG_HEADING = "## 2026-09-10 — Repo setup and sync status"

NEXT_FREE = re.compile(r"^\*\*Next free IDs: REC-S-(\d{3}), RUN-S-(\d{3})\*\*\s*$")
REC_HEADING = re.compile(r"^### (REC-S-(\d{3})) : \S")
RUN_HEADING = re.compile(r"^### (RUN-S-(\d{3})) :")
REC_ANY = re.compile(r"\bREC-S-(\d{3})\b")
RUN_ANY = re.compile(r"\bRUN-S-(\d{3})\b")
FIELD_LINE = re.compile(r"^- ([^:]+):")
DATED_H2 = re.compile(r"^## \d{4}-\d{2}-\d{2}")
SEPARATOR_CELL = re.compile(r"^:?-{3,}:?$")
STALE_PATTERNS = (
    "01-CURRENT-STATUS", "current-status.md", '"To try"', "'To try'", '"Tried"', "'Tried'",
    "STATUS_FILE", "uses_split_tracking",
)
STALE_ALLOW = ("retired", "Do not recreate")


# ----------------------------------------------------------------------------- helpers

def rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO).as_posix()
    except ValueError:
        return str(path)


def read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None


def unfenced(text: str) -> list[tuple[int, str, bool]]:
    """(line number, line, inside a ``` fence) for every line."""
    out, fence = [], False
    for number, line in enumerate(text.splitlines(), 1):
        if line.lstrip().startswith("```"):
            out.append((number, line, True))
            fence = not fence
            continue
        out.append((number, line, fence))
    return out


def h2_headings(text: str) -> list[str]:
    return [line[3:].strip() for _, line, fenced in unfenced(text) if not fenced and line.startswith("## ")]


def h2_section(text: str, prefix: str) -> list[str]:
    """Lines (outside fences included) under the first H2 starting with ``prefix``."""
    out, inside = [], False
    for _, line, fenced in unfenced(text):
        if not fenced and line.startswith("## "):
            if inside:
                break
            inside = line[3:].strip().startswith(prefix)
            continue
        if inside:
            out.append(line)
    return out


def split_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def first_table(lines: list[str]) -> tuple[list[str], list[list[str]]]:
    """Header cells and data rows of the first markdown table in ``lines``."""
    header: list[str] = []
    rows: list[list[str]] = []
    started = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("|"):
            cells = split_row(stripped)
            if not started:
                header, started = cells, True
            elif all(SEPARATOR_CELL.match(c) for c in cells if c):
                continue
            else:
                rows.append(cells)
        elif started:
            break
    return header, rows


def blocks(lines: list[str], heading: re.Pattern[str]) -> list[tuple[re.Match[str], list[str]]]:
    """Split ``lines`` into blocks that start at lines matching ``heading`` (outside fences)."""
    out: list[tuple[re.Match[str], list[str]]] = []
    fence = False
    for line in lines:
        if line.lstrip().startswith("```"):
            fence = not fence
        match = None if fence else heading.match(line)
        if match:
            out.append((match, []))
        elif out:
            if not fence and (line.startswith("### ") or line.startswith("## ")):
                out.append((None, []))  # type: ignore[arg-type]  # a different heading ends the block
            else:
                out[-1][1].append(line)
    return [(m, body) for m, body in out if m is not None]


def first_nonblank(lines: list[str]) -> str:
    for line in lines:
        if line.strip():
            return line.strip()
    return ""


def fields(body: list[str], known: list[str]) -> list[str]:
    names = []
    for line in body:
        match = FIELD_LINE.match(line)
        if match and match.group(1).strip() in known:
            names.append(match.group(1).strip())
    return names


def field_value(body: list[str], name: str) -> str:
    """Text of a top-level '- Name:' field, including its indented continuation lines."""
    value, inside = [], False
    for line in body:
        match = FIELD_LINE.match(line)
        if match:
            if inside:
                break
            if match.group(1).strip() == name:
                inside = True
                value.append(line.split(":", 1)[1])
            continue
        if inside and line[:1].isspace():
            value.append(line)
        elif inside and line.strip():
            break
    return " ".join(part.strip() for part in value)


def next_free(text: str) -> tuple[int, int] | None:
    for line in text.splitlines():
        match = NEXT_FREE.match(line.strip())
        if match:
            return int(match.group(1)), int(match.group(2))
    return None


class Report:
    def __init__(self) -> None:
        self.problems: list[str] = []
        self.oks: list[str] = []

    def bad(self, path: Path | str, problem: str) -> None:
        name = path if isinstance(path, str) else rel(path)
        self.problems.append(f"- {name}: {problem}")


# ----------------------------------------------------------------------------- checks

def check_to_try(report: Report) -> None:
    path = NOTES / "to-try.md"
    text = read(path)
    if text is None:
        report.bad(path, "missing")
        return
    before = len(report.problems)
    lines = text.splitlines()
    if AGENT_LINE not in [line.strip() for line in lines[:5]]:
        report.bad(path, f"`{AGENT_LINE}` is not within the first 5 lines")
    ids = next_free(text)
    if ids is None:
        report.bad(path, "no header line `**Next free IDs: REC-S-###, RUN-S-###**`")
        ids = (0, 0)

    headings = h2_headings(text)
    positions = []
    for prefix in TO_TRY_H2:
        index = next((i for i, h in enumerate(headings) if h.startswith(prefix)), None)
        if index is None:
            report.bad(path, f"missing H2 section `## {prefix}`")
        positions.append(index)
    found = [p for p in positions if p is not None]
    if found != sorted(found):
        report.bad(path, f"H2 sections out of order; expected {TO_TRY_H2}")

    plan = [l for l in h2_section(text, "Plan of record") if l.strip() and not l.strip().startswith("```")]
    plan = [l for l in plan if l.strip() != "---"]
    if len(plan) > 12:
        report.bad(path, f"Plan of record has {len(plan)} non-blank lines (max 12)")

    header, rows = first_table(h2_section(text, "Ranked queue"))
    if header != QUEUE_HEADER:
        report.bad(path, f"Ranked queue header is {header}, expected {QUEUE_HEADER}")
    queue_ids: list[str] = []
    for expected_rank, cells in enumerate(rows, 1):
        cells = cells + [""] * (len(QUEUE_HEADER) - len(cells))
        if cells[0] != str(expected_rank):
            report.bad(path, f"queue rank `{cells[0]}` should be {expected_rank}")
        if not re.fullmatch(r"REC-S-\d{3}", cells[1]):
            report.bad(path, f"queue row {expected_rank}: `{cells[1]}` is not a REC-S ID")
        if not cells[3]:
            report.bad(path, f"queue row {expected_rank} ({cells[1]}): empty Step")
        queue_ids.append(cells[1])
    duplicates = sorted({i for i in queue_ids if queue_ids.count(i) > 1})
    if duplicates:
        report.bad(path, f"duplicate queue IDs: {duplicates}")

    recipe_ids: list[str] = []
    recipes = h2_section(text, "Recipes")
    for line in recipes:
        if line.startswith("### ") and not REC_HEADING.match(line):
            report.bad(path, f"heading under Recipes is not `### REC-S-### : <title>`: {line[:60]}")
    mapping: dict[str, list[str]] = {}
    for match, body in blocks(recipes, REC_HEADING):
        rec = match.group(1)
        recipe_ids.append(rec)
        if first_nonblank(body) != AGENT_LINE or (body and body[0].strip() != AGENT_LINE):
            report.bad(path, f"{rec}: the line after the heading must be `{AGENT_LINE}`")
        got = fields(body, RECIPE_FIELDS)
        if got != RECIPE_FIELDS:
            missing = [f for f in RECIPE_FIELDS if f not in got]
            extra = sorted({f for f in got if got.count(f) > 1})
            detail = f"missing {missing}" if missing else ("duplicated " + str(extra) if extra else "out of order")
            report.bad(path, f"{rec}: template fields wrong ({detail})")
        for field in RECIPE_FIELDS:
            if field in got and not field_value(body, field):
                report.bad(path, f"{rec}: field `{field}` is empty")
        synthesis = field_value(body, "Synthesis")
        for token in re.findall(r"\b([RQ]\d{1,2})\b", synthesis):
            mapping.setdefault(token, []).append(rec)
    duplicates = sorted({i for i in recipe_ids if recipe_ids.count(i) > 1})
    if duplicates:
        report.bad(path, f"duplicate recipe IDs: {duplicates}")
    if set(queue_ids) != set(recipe_ids):
        report.bad(
            path,
            f"queue IDs and recipe IDs differ: only in queue {sorted(set(queue_ids) - set(recipe_ids))}, "
            f"only in Recipes {sorted(set(recipe_ids) - set(queue_ids))}",
        )

    rejected = h2_section(text, "Rejected")
    if not any(line.startswith("### REC-S-017 ") for line in rejected):
        report.bad(path, "REC-S-017 is not a heading under `## Rejected`")
    rejected_ids = [m.group(1) for m, _ in blocks(rejected, REC_HEADING)]
    for rec in rejected_ids:
        if rec in recipe_ids:
            report.bad(path, f"{rec} is both a recipe and rejected")

    tried_text = read(NOTES / "tried.md") or ""
    results_text = read(NOTES / "results.md") or ""
    tried_ids = {m.group(1) for line in tried_text.splitlines() for m in [REC_HEADING.match(line)] if m}
    for rec in sorted(set(recipe_ids) & tried_ids):
        report.bad(path, f"{rec} is a recipe here and also a `### ` entry in tried.md (a recipe lives in one file)")
    used = [line for t in (text, tried_text, results_text) for line in t.splitlines() if "Next free IDs" not in line]
    all_rec = [int(n) for line in used for n in REC_ANY.findall(line)]
    if all_rec and ids[0] and max(all_rec) >= ids[0]:
        report.bad(path, f"REC-S-{max(all_rec):03d} is used but Next free REC is REC-S-{ids[0]:03d}")

    for n in range(1, 13):
        if f"R{n}" not in mapping:
            report.bad(path, f"synthesis approach R{n} is not named in any recipe's Synthesis field")
    for n in range(1, 12):
        if f"Q{n}" not in mapping:
            report.bad(path, f"synthesis open question Q{n} is not named in any recipe's Synthesis field")

    if len(report.problems) == before:
        report.oks.append(
            f"to-try.md OK: {len(recipe_ids)} recipes, {len(queue_ids)} queue rows, next free REC-S-{ids[0]:03d}"
        )
        r_map = ", ".join(f"R{n}={'/'.join(mapping[f'R{n}'])}" for n in range(1, 13))
        q_map = ", ".join(f"Q{n}={'/'.join(mapping[f'Q{n}'])}" for n in range(1, 12))
        report.oks.append(f"  synthesis mapping: {r_map}; rejected: {', '.join(rejected_ids) or 'none'}")
        report.oks.append(f"  open questions: {q_map}")


def check_tried(report: Report) -> None:
    path = NOTES / "tried.md"
    text = read(path)
    if text is None:
        report.bad(path, "missing")
        return
    before = len(report.problems)
    if AGENT_LINE not in [line.strip() for line in text.splitlines()[:5]]:
        report.bad(path, f"`{AGENT_LINE}` is not within the first 5 lines")
    entries = blocks(text.splitlines(), REC_HEADING)
    for match, body in entries:
        rec = match.group(1)
        if not body or body[0].strip() != AGENT_LINE:
            report.bad(path, f"{rec}: the line after the heading must be `{AGENT_LINE}`")
        got = fields(body, TRIED_FIELDS)
        if got != TRIED_FIELDS:
            report.bad(path, f"{rec}: fields {got}, expected {TRIED_FIELDS}")
        verdict = field_value(body, "Verdict")
        if not verdict.startswith(VERDICTS):
            report.bad(path, f"{rec}: Verdict `{verdict[:30]}` does not start with {'/'.join(VERDICTS)}")
    if len(report.problems) == before:
        report.oks.append(f"tried.md OK: {len(entries)} entries")


def check_results(report: Report) -> None:
    path = NOTES / "results.md"
    text = read(path)
    if text is None:
        report.bad(path, "missing")
        return
    before = len(report.problems)
    if AGENT_LINE not in [line.strip() for line in text.splitlines()[:5]]:
        report.bad(path, f"`{AGENT_LINE}` is not within the first 5 lines")
    best = h2_section(text, "Current best")
    _, rows = first_table(best)
    for prefix in RESULTS_ROWS:
        if not any(cells and cells[0].startswith(prefix) for cells in rows):
            report.bad(path, f"Current best table has no row starting `{prefix}`")
    if not any(line.strip() == "### What the score responds to" for line in best):
        report.bad(path, "`### What the score responds to` is not inside `## Current best`")

    _, log_rows = first_table(h2_section(text, "Run log"))
    run_ids = [cells[0] for cells in log_rows if cells and RUN_ANY.fullmatch(cells[0])]
    details = {m.group(1): body for m, body in blocks(text.splitlines(), RUN_HEADING)}
    for run in run_ids:
        if run not in details:
            report.bad(path, f"{run} is in the Run log but has no `### {run} :` detail block")
        elif first_nonblank(details[run]) != AGENT_LINE:
            report.bad(path, f"{run}: detail block does not open with `{AGENT_LINE}`")
    ids = next_free(read(NOTES / "to-try.md") or "")
    all_run = [int(n) for n in RUN_ANY.findall(text)]
    if ids and all_run and max(all_run) >= ids[1]:
        report.bad(path, f"RUN-S-{max(all_run):03d} is used but Next free RUN is RUN-S-{ids[1]:03d}")
    if len(report.problems) == before:
        report.oks.append(f"results.md OK: {len(rows)} Current best rows, {len(run_ids)} runs with detail blocks")


def check_absent(report: Report) -> None:
    path = NOTES / RETIRED_STATUS
    if path.exists():
        report.bad(path, "exists; it was retired on 2026-10-09 (content lives in results.md and to-try.md)")
    else:
        report.oks.append(f"{rel(path)} absent (retired) OK")


def check_templates(report: Report) -> None:
    before = len(report.problems)
    if (TEMPLATES / "current-status.md").exists():
        report.bad(TEMPLATES / "current-status.md", "still exists (replaced by the three trio templates)")
    for name in ("to-try.md", "tried.md", "results.md"):
        path = TEMPLATES / name
        text = read(path)
        if text is None:
            report.bad(path, "missing")
            continue
        for placeholder in ("<AGENT LABEL>", "<X>"):
            if placeholder not in text:
                report.bad(path, f"no `{placeholder}` placeholder")
        leaked = re.findall(r"(?:REC|RUN)-S-\d", text)
        if leaked:
            report.bad(path, f"contains Siddhant IDs {sorted(set(leaked))}")
        mine = read(NOTES / name)
        if mine is not None and h2_headings(text) != h2_headings(mine):
            report.bad(path, f"H2 headings {h2_headings(text)} differ from {rel(NOTES / name)} {h2_headings(mine)}")
        if name == "to-try.md":
            header, rows = first_table(h2_section(text, "Ranked queue"))
            if header != QUEUE_HEADER:
                report.bad(path, f"Ranked queue header is {header}, expected {QUEUE_HEADER}")
            if rows:
                report.bad(path, "Ranked queue in the template should have no rows")
    if len(report.problems) == before:
        report.oks.append("templates OK: to-try.md, tried.md, results.md (current-status.md absent)")


def stale_targets() -> list[Path]:
    kiro = REPO / ".kiro"
    paths = list((kiro / "steering").glob("*.md"))
    paths += list((kiro / "skills").glob("**/SKILL.md"))
    paths += list((kiro / "hooks" / "scripts").glob("*.py"))
    paths += list((kiro / "skills").glob("**/scripts/*.py"))
    paths += list((kiro / "templates").glob("*.md"))
    paths += list((REPO / "STEERING").glob("*.md"))
    paths += [REPO / "AGENT_NOTES" / "README.md"]
    paths += [NOTES / n for n in ("to-try.md", "tried.md", "results.md")]
    return sorted({p for p in paths if p.is_file() and p.name != "01-CORRECTIONS-LOG.md"})


def check_stale_refs(report: Report) -> None:
    before = len(report.problems)
    targets = stale_targets()
    for path in targets:
        for number, line in enumerate((read(path) or "").splitlines(), 1):
            hits = [p for p in STALE_PATTERNS if p in line]
            if hits and not any(a in line for a in STALE_ALLOW):
                report.bad(f"{rel(path)}:{number}", f"stale reference {hits}: {line.strip()[:100]}")
    if len(report.problems) == before:
        report.oks.append(f"stale-refs OK: {len(targets)} files scanned (STEERING/01-CORRECTIONS-LOG.md is history, skipped)")


def fenced_after(text: str, heading: str) -> str | None:
    lines = text.splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.strip() == heading)
    except StopIteration:
        return None
    body, inside = [], False
    for line in lines[start + 1 :]:
        if line.lstrip().startswith("```"):
            if inside:
                return "\n".join(body)
            inside = True
            continue
        if inside:
            body.append(line)
        elif line.startswith("## ") or line.startswith("### "):
            return None
    return None


def hook_prompt(path: Path) -> str | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data["hooks"][0]["action"]["prompt"]
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return None


def check_hook_prompt(report: Report) -> None:
    before = len(report.problems)
    block = fenced_after(read(STEERING_05) or "", "### Recreating the experiment-tracking hook")
    if block is None:
        report.bad(STEERING_05, "no fenced block after `### Recreating the experiment-tracking hook`")
        return
    parent = hook_prompt(PARENT_HOOK)
    repo_copy = hook_prompt(REPO_HOOK)
    if parent is None and repo_copy is None:
        report.bad(STEERING_05, "neither experiment-tracking.json copy could be read")
        return
    if parent is not None and block != parent.rstrip("\n"):
        report.bad(STEERING_05, f"fenced prompt differs from {PARENT_HOOK} (byte-exact compare)")
    if repo_copy is not None and block.replace("getting-started/", "") != repo_copy.rstrip("\n"):
        report.bad(STEERING_05, "fenced prompt minus `getting-started/` prefixes differs from .kiro/hooks/experiment-tracking.json")
    if len(report.problems) == before:
        checked = [p for p, v in ((PARENT_HOOK, parent), (REPO_HOOK, repo_copy)) if v is not None]
        report.oks.append(f"hook-prompt OK: STEERING/05 block matches {len(checked)} definition(s), {len(block)} chars")


def check_log(report: Report) -> None:
    path = NOTES / "00-PROGRESS-LOG.md"
    text = read(path)
    if text is None:
        report.bad(path, "missing")
        return
    before = len(report.problems)
    lines = text.splitlines()
    # Newest entry on top: every dated entry must open with the agent line, dates must not
    # increase going down, and the two history entries must still exist (append-only log).
    dated = [i for i, line in enumerate(lines) if DATED_H2.match(line)]
    if not dated:
        report.bad(path, "no dated `## YYYY-MM-DD — title` entry found")
    for i in dated:
        if first_nonblank(lines[i + 1 :]) != AGENT_LINE:
            report.bad(path, f"the line after `{lines[i].strip()}` must be `{AGENT_LINE}`")
    dates = [lines[i].strip()[3:13] for i in dated]
    if any(a < b for a, b in zip(dates, dates[1:])):
        report.bad(path, f"entries are not newest-first: {dates}")
    stripped = [line.strip() for line in lines]
    for heading in (LOG_HEADING, OLD_LOG_HEADING):
        if heading not in stripped:
            report.bad(path, f"history entry `{heading}` is missing")
    if len(report.problems) == before:
        report.oks.append("00-PROGRESS-LOG.md OK: newest entry and agent line in place")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=["to-try", "tried", "results"])
    parser.add_argument("--templates", action="store_true")
    parser.add_argument("--stale-refs", action="store_true")
    parser.add_argument("--hook-prompt", action="store_true")
    parser.add_argument("--log", action="store_true")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    trio = {"to-try": check_to_try, "tried": check_tried, "results": check_results}
    extras = {"templates": check_templates, "stale_refs": check_stale_refs,
              "hook_prompt": check_hook_prompt, "log": check_log}
    selected: list = []
    if args.all:
        selected = [*trio.values(), check_absent, *extras.values()]
    else:
        if args.only:
            selected.append(trio[args.only])
        selected += [fn for key, fn in extras.items() if getattr(args, key)]
        if not selected:
            selected = [*trio.values(), check_absent]

    report = Report()
    for check in selected:
        check(report)
    for line in report.problems:
        print(line)
    if report.problems:
        print(f"{len(report.problems)} problem(s) found.")
        return 1
    for line in report.oks:
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
