"""Behaviour test for the Kiro hook scripts, run in a throwaway copy of the repo.

Standard library only. Copies `.kiro/hooks/scripts/`, `.kiro/team.json`, `.kiro/templates/`
and Siddhant's tracking files into a temp folder, then runs notes_freshness.py,
session_brief.py, prompt_router.py and scoreboard.py there. The scripts locate the repo as
`parents[3]` of their own path, so they treat the temp folder as the repo: the real
`.kiro/hooks/.state/` markers and notes are never touched. The temp folder is always removed.

Usage (from the repo root, getting-started/):

    uv run --no-project python SIDDHANT_WORK/tools/hook_sandbox_test.py

Prints one line per case and `ALL HOOK CHECKS PASSED` (exit 0), or the failures (exit 1).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NOTES_REL = Path("AGENT_NOTES") / "SIDDHANT_AGENT"
TRIO = ("to-try.md", "tried.md", "results.md")
QUEUE_LINE = re.compile(r"^  \d+ \| REC-S-\d{3} \|", re.MULTILINE)
RETIRED = "01-CURRENT-STATUS"

failures: list[str] = []


def check(case: str, condition: bool, detail: str) -> None:
    print(f"[{'ok' if condition else 'FAIL'}] {case}: {detail}")
    if not condition:
        failures.append(f"{case}: {detail}")


def set_mtime(path: Path, stamp: float) -> None:
    os.utime(path, (stamp, stamp))


def build_sandbox(tmp: Path) -> None:
    shutil.copytree(
        REPO / ".kiro" / "hooks" / "scripts",
        tmp / ".kiro" / "hooks" / "scripts",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    shutil.copy2(REPO / ".kiro" / "team.json", tmp / ".kiro" / "team.json")
    shutil.copytree(REPO / ".kiro" / "templates", tmp / ".kiro" / "templates")
    (tmp / NOTES_REL).mkdir(parents=True)
    for name in (*TRIO, "00-PROGRESS-LOG.md"):
        shutil.copy2(REPO / NOTES_REL / name, tmp / NOTES_REL / name)
    (tmp / "SIDDHANT_WORK").mkdir()


def make_env(tmp: Path, **extra: str) -> dict[str, str]:
    env = dict(os.environ)
    env.pop("AIMO_AGENT_OWNER", None)
    env["COMPUTERNAME"] = "SIDDHANT"
    env["GIT_CEILING_DIRECTORIES"] = str(tmp.parent)  # never discover the real repo
    env["GIT_ALLOW_PROTOCOL"] = "none"  # git fetch fails offline instead of touching the network
    env["GIT_TERMINAL_PROMPT"] = "0"
    env.update(extra)
    return env


def run(tmp: Path, script: str, stdin: str = "{}", **extra_env: str) -> tuple[int, str, str]:
    proc = subprocess.run(
        [sys.executable, str(tmp / ".kiro" / "hooks" / "scripts" / script)],
        input=stdin,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=make_env(tmp, **extra_env),
        cwd=tmp,
        timeout=90,
    )
    return proc.returncode, proc.stdout, proc.stderr


def block_reason(case: str, code: int, out: str) -> str:
    """Assert a single-line JSON block decision with exactly the keys decision/reason."""
    check(case, code == 0, f"exit code {code}")
    try:
        data = json.loads(out.strip())
    except json.JSONDecodeError:
        check(case, False, f"stdout is not JSON: {out.strip()[:120]!r}")
        return ""
    check(case, isinstance(data, dict) and set(data) == {"decision", "reason"},
          f"keys {sorted(data) if isinstance(data, dict) else type(data).__name__}")
    check(case, data.get("decision") == "block", f"decision {data.get('decision')!r}")
    check(case, len(out.strip().splitlines()) == 1, "block output is one JSON line")
    return str(data.get("reason", ""))


def write_result(tmp: Path, run_id: str, stamp: float) -> Path:
    path = tmp / "SIDDHANT_WORK" / "experiments" / run_id / "results.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"exp_id": run_id, "created": "2026-10-09T00:00:00", "metrics": {}}), encoding="utf-8")
    set_mtime(path, stamp)
    return path


def real_next_free() -> str:
    text = (REPO / NOTES_REL / "to-try.md").read_text(encoding="utf-8")
    match = re.search(r"\*\*Next free IDs:\s*(.+?)\*\*", text)
    return match.group(1).strip() if match else "<missing>"


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass
    tmp = Path(tempfile.mkdtemp(prefix="aimo-hooktest-"))
    try:
        build_sandbox(tmp)
        notes = tmp / NOTES_REL
        tracked = [notes / n for n in (*TRIO, "00-PROGRESS-LOG.md")]
        now = time.time()

        # 1. Clean state: no results, no work files -> silent.
        for path in tracked:
            set_mtime(path, now)
        code, out, err = run(tmp, "notes_freshness.py")
        check("1 clean", code == 0 and out.strip() == "", f"exit {code}, stdout {out.strip()[:80]!r} {err.strip()[:80]}")

        # 2. A results.json newer than results.md -> one block naming the trio and the run.
        for path in tracked:
            set_mtime(path, now - 3600)
        write_result(tmp, "RUN-S-999", now)
        code, out, _ = run(tmp, "notes_freshness.py")
        reason = block_reason("2 new result", code, out)
        for needle in ("results.md", "tried.md", "to-try.md", "RUN-S-999"):
            check("2 new result", needle in reason, f"reason mentions {needle}")
        check("2 new result", RETIRED not in reason, f"reason has no {RETIRED}")

        # 3. Same trigger again -> loop protection keeps it silent.
        code, out, _ = run(tmp, "notes_freshness.py")
        check("3 loop protection", code == 0 and out.strip() == "", f"exit {code}, stdout {out.strip()[:80]!r}")

        # 4. stop_hook_active short-circuits; a fresh result then blocks again.
        write_result(tmp, "RUN-S-998", now + 5)
        code, out, _ = run(tmp, "notes_freshness.py", '{"stop_hook_active": true}')
        check("4 stop_hook_active", code == 0 and out.strip() == "", f"exit {code}, stdout {out.strip()[:80]!r}")
        code, out, _ = run(tmp, "notes_freshness.py")
        reason = block_reason("4 second result", code, out)
        check("4 second result", "RUN-S-998" in reason, "reason mentions RUN-S-998")

        # 5. A missing trio file -> ask to create it from the templates.
        results_md = notes / "results.md"
        moved = notes / "results.md.away"
        results_md.rename(moved)
        try:
            code, out, _ = run(tmp, "notes_freshness.py")
            reason = block_reason("5 missing results.md", code, out)
            for needle in ("results.md", ".kiro/templates/"):
                check("5 missing results.md", needle in reason, f"reason mentions {needle}")
            check("5 missing results.md", RETIRED not in reason, f"reason has no {RETIRED}")
        finally:
            moved.rename(results_md)

        # 6. Unregistered device -> never blocks.
        code, out, _ = run(tmp, "notes_freshness.py", COMPUTERNAME="NOT-A-DEVICE")
        check("6 unregistered device", code == 0 and out.strip() == "", f"exit {code}, stdout {out.strip()[:80]!r}")

        # 7. Work files changed with no recent log entry -> ask for a progress-log entry.
        set_mtime(results_md, now + 120)
        set_mtime(notes / "00-PROGRESS-LOG.md", now - 7200)
        work_file = tmp / "SIDDHANT_WORK" / "tools" / "x.py"
        work_file.parent.mkdir(parents=True, exist_ok=True)
        work_file.write_text("x = 1\n", encoding="utf-8")
        set_mtime(work_file, now)
        code, out, _ = run(tmp, "notes_freshness.py")
        reason = block_reason("7 unlogged work", code, out)
        check("7 unlogged work", "00-PROGRESS-LOG.md" in reason, "reason mentions 00-PROGRESS-LOG.md")

        # 8. Session brief reads Current best, the top 5 queue rows and Next free IDs.
        code, out, _ = run(tmp, "session_brief.py")
        check("8 session brief", code == 0, f"exit code {code}")
        check("8 session brief", "Current best (from your results.md)" in out, "has 'Current best (from your results.md)'")
        rows = QUEUE_LINE.findall(out)
        check("8 session brief", len(rows) == 5, f"{len(rows)} queue rows (want 5)")
        check("8 session brief", bool(rows) and rows[0].startswith("  1 | "), "first queue row is rank 1")
        expected = f"Next free IDs (to-try.md): {real_next_free()}"
        check("8 session brief", expected in out, f"has '{expected}'")
        check("8 session brief", RETIRED not in out, f"no {RETIRED}")

        # 9. Missing to-try.md -> the brief says to create it from the templates.
        to_try = notes / "to-try.md"
        moved = notes / "to-try.md.away"
        to_try.rename(moved)
        try:
            code, out, _ = run(tmp, "session_brief.py")
            check("9 brief missing to-try", code == 0, f"exit code {code}")
            check("9 brief missing to-try", "to-try.md" in out and ".kiro/templates/" in out,
                  "mentions to-try.md and .kiro/templates/")
        finally:
            moved.rename(to_try)

        # 10. Prompt router points score reports at the trio.
        code, out, _ = run(tmp, "prompt_router.py", USER_PROMPT="codabench scored accuracy 0.55")
        check("10 prompt router", code == 0, f"exit code {code}")
        check("10 prompt router", "results.md, tried.md and to-try.md" in out, "mentions the trio")
        check("10 prompt router", RETIRED not in out, f"no {RETIRED}")

        # 11. Scoreboard CLI still works.
        code, out, _ = run(tmp, "scoreboard.py")
        check("11 scoreboard", code == 0 and out.startswith(("Updated:", "Unchanged:")), f"exit {code}, stdout {out.strip()[:80]!r}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    check("cleanup", not tmp.exists(), f"sandbox {tmp.name} removed")

    if failures:
        print(f"{len(failures)} HOOK CHECK(S) FAILED")
        return 1
    print("ALL HOOK CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
