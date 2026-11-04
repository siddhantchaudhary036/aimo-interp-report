#!/usr/bin/env python3
"""Repair UTF-8 text that was read as cp1252 and re-saved as UTF-8 ("Ã—" for "×"). **Agent: Siddhant's agent**.

Line by line: re-encode each character to its cp1252 byte (C1 controls U+0080-U+009F map to the same byte,
as .NET's Windows-1252 decoder produced them) and decode the bytes as UTF-8. A line is replaced only if
that round trip succeeds and changes it, so lines that were written correctly later are left alone.

  .venv\\Scripts\\python.exe SIDDHANT_WORK/tools/fix_mojibake.py <file> [<file> ...] [--check]
"""
from __future__ import annotations

import sys
from pathlib import Path


def _to_bytes(line: str) -> bytes | None:
    out = bytearray()
    for ch in line:
        o = ord(ch)
        if o < 0x80:
            out.append(o)
            continue
        try:
            out += ch.encode("cp1252")
        except UnicodeEncodeError:
            if 0x80 <= o <= 0x9F:
                out.append(o)
            else:
                return None
    return bytes(out)


def fix_line(line: str) -> str:
    b = _to_bytes(line)
    if b is None:
        return line
    try:
        fixed = b.decode("utf-8")
    except UnicodeDecodeError:
        return line
    return fixed


def main(argv: list[str]) -> int:
    check = "--check" in argv
    files = [a for a in argv if a != "--check"]
    bad = 0
    for f in files:
        p = Path(f)
        text = p.read_text(encoding="utf-8")
        lines = text.split("\n")
        new = [fix_line(l) for l in lines]
        n = sum(a != b for a, b in zip(lines, new))
        bad += n
        print(f"{f}: {n} line(s) {'to fix' if check else 'fixed'}")
        if n and not check:
            p.write_text("\n".join(new), encoding="utf-8", newline="\n")
    return 1 if (check and bad) else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
