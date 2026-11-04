#!/usr/bin/env python3
"""Small edits to AGENT_NOTES/SIDDHANT_AGENT/to-try.md that are error-prone by hand. **Agent: Siddhant's agent**.

  .venv\\Scripts\\python.exe SIDDHANT_WORK/tools/queue_tool.py renumber
  .venv\\Scripts\\python.exe SIDDHANT_WORK/tools/queue_tool.py remove REC-S-057   # queue row + recipe block, then renumber

`remove` is for a recipe that moved to tried.md (a recipe lives in one file; check_tracking_files.py).
Exists because inline `python -c` with regexes breaks on PowerShell quoting (2026-10-12).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

TO_TRY = Path(__file__).resolve().parents[2] / "AGENT_NOTES" / "SIDDHANT_AGENT" / "to-try.md"
ROW = re.compile(r"^\| [^|]+ \| (REC-S-\d{3}) \|")


def renumber(lines: list[str]) -> int:
    start = lines.index("## Ranked queue")
    end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith("## "))
    k = 0
    for i in range(start, end):
        if ROW.match(lines[i]):
            k += 1
            lines[i] = re.sub(r"^\| [^|]+ \|", f"| {k} |", lines[i], count=1)
    return k


def remove(lines: list[str], rec: str) -> list[str]:
    out = [l for l in lines if not (ROW.match(l) and ROW.match(l).group(1) == rec)]
    head = next((i for i, l in enumerate(out) if l.startswith(f"### {rec} :")), None)
    if head is not None:
        nxt = next((i for i in range(head + 1, len(out)) if out[i].startswith("### ") or out[i].startswith("## ")), len(out))
        out = out[:head] + out[nxt:]
    return out


def main(argv: list[str]) -> int:
    lines = TO_TRY.read_text(encoding="utf-8").split("\n")
    if argv[:1] == ["remove"] and len(argv) == 2:
        lines = remove(lines, argv[1])
    elif argv[:1] != ["renumber"]:
        raise SystemExit(__doc__)
    k = renumber(lines)
    TO_TRY.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"to-try.md: {k} queue rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
