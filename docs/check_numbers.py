"""Check every sourced number in the extended report and the README against the file it names.

    python docs/check_numbers.py                      # checks docs/extended-report.md and README.md
    python docs/check_numbers.py path/to/file.md ...
    python docs/check_numbers.py -v                   # also list numbers whose source is outside the public archive

A sourced number is written as  `0.75 <!-- outputs/within_between.json: positive_control > qwen_Q1 > within_case -->`.
The checker takes the number (or, for a list-valued source, the last k numbers) written just before the comment on the
same line and compares it with the source after rounding to the written precision.

Source syntax (`PATH: SPEC [| modifier]`):
- JSON: keys joined by ` > `; integers index lists.            e.g. `outputs/power.json: worlds > lab-fit > pi`
- CSV / JSONL: `col=val, col=val > column` (first matching row), or `rows(col=val, ...)` (number of matching rows).
- `.tex` macro file: the macro name.                            e.g. `SIDDHANT_WORK/writeup/paper/numbers.tex: ntests`
- `text`: the number as written must appear verbatim in the file (for notes, logs and pre-registrations).
Modifiers: `| pct` (x100), `| neg` (negate), `| len` (length of a list), `| 1-` (one minus the value).

Paths are relative to the archive root; `SIDDHANT_WORK/...` paths point into our working folder and are reported as
`unavailable` when the checker runs from the public archive alone.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
COMMENT = re.compile(r"<!--\s*(?P<src>.*?)\s*-->")
NUM = re.compile(r"(?<![\w.])[\u2212-]?\d+(?:,\d{3})*(?:\.\d+)?")


def find_work() -> Path | None:
    for p in [ROOT, *ROOT.parents]:
        if (p / "SIDDHANT_WORK").is_dir():
            return p / "SIDDHANT_WORK"
        if p.name == "SIDDHANT_WORK":
            return p
    return None


WORK = find_work()


def resolve(path: str) -> Path | None:
    cands = []
    if path.startswith("SIDDHANT_WORK/"):
        if WORK is not None:
            cands.append(WORK / path[len("SIDDHANT_WORK/"):])
    elif path.startswith("aimo-interp/"):
        if WORK is not None:
            cands.append(WORK.parent.parent / path[len("aimo-interp/"):])
    elif path.startswith("getting-started/"):
        if WORK is not None:
            cands.append(WORK.parent / path[len("getting-started/"):])
    else:
        cands.append(ROOT / path)
        if path.startswith("outputs/"):
            cands.append(ROOT / "out" / path[len("outputs/"):])
        if WORK is not None:
            cands.append(WORK / "writeup" / "release" / path)
            cands.append(WORK / "writeup" / path)
    for c in cands:
        if c.is_file():
            return c
    return None


def to_float(tok: str) -> float:
    return float(tok.replace("\u2212", "-").replace(",", ""))


def decimals(tok: str) -> int:
    t = tok.replace(",", "")
    return len(t.split(".")[1]) if "." in t else 0


def lookup_json(obj, spec: str):
    for k in [s.strip() for s in spec.split(" > ")]:
        if isinstance(obj, list):
            obj = obj[int(k)]
        else:
            obj = obj[k]
    return obj


def lookup_csv(path: Path, spec: str):
    if path.suffix == ".jsonl":
        rows = [{k: str(v) for k, v in json.loads(l).items()} for l in path.open(encoding="utf-8") if l.strip()]
    else:
        rows = list(csv.DictReader(path.open(encoding="utf-8")))
    m = re.fullmatch(r"rows\((.*)\)", spec.strip())
    if m:
        conds = [c.split("=", 1) for c in m.group(1).split(",") if c.strip()]
        return sum(all(r[k.strip()] == v.strip() for k, v in conds) for r in rows)
    filt, col = spec.rsplit(" > ", 1)
    conds = [c.split("=", 1) for c in filt.split(",") if c.strip()]
    for r in rows:
        if all(r[k.strip()] == v.strip() for k, v in conds):
            v = r[col.strip()]
            try:
                return json.loads(v)
            except Exception:
                return float(v)
    raise KeyError(f"no row matches {filt}")


def lookup_tex(path: Path, key: str):
    text = path.read_text(encoding="utf-8")
    m = re.search(r"\\csname num@" + re.escape(key) + r"\\endcsname\{(.*)\}\s*$", text, re.M)
    if not m:
        raise KeyError(key)
    nums = [to_float(t) for t in NUM.findall(m.group(1).replace("\\ensuremath{-}", "-"))]
    return nums if len(nums) > 1 else nums[0]


def apply_mod(v, mod: str | None):
    if not mod:
        return v
    f = {"pct": lambda x: x * 100, "neg": lambda x: -x, "1-": lambda x: 1 - x}.get(mod)
    if mod == "len":
        return len(v)
    if f is None:
        raise ValueError(f"unknown modifier {mod}")
    return [f(x) for x in v] if isinstance(v, list) else f(v)


def close(tok: str, v: float) -> bool:
    x = to_float(tok)
    return abs(x - v) <= 0.5 * 10 ** (-decimals(tok)) + 1e-9


def check_file(md: Path):
    results = []
    for lineno, line in enumerate(md.read_text(encoding="utf-8").splitlines(), 1):
        last_end = 0
        for m in COMMENT.finditer(line):
            src = m.group("src").strip()
            before = line[last_end:m.start()]
            last_end = m.end()
            if src.lower().startswith("unsourced"):
                toks = NUM.findall(before)
                results.append({"file": md.name, "line": lineno, "src": src, "written": toks[-1] if toks else None,
                                "source": None, "status": "UNSOURCED"})
                continue
            if ":" not in src or src.lower().startswith(("note", "pending", "toy")):
                continue
            path_s, spec = src.split(":", 1)
            path_s, spec = path_s.strip(), spec.strip()
            mod = None
            if " | " in spec:
                spec, mod = [s.strip() for s in spec.rsplit(" | ", 1)]
            toks = NUM.findall(re.sub(r"<!--.*?-->", "", before))
            rec = {"file": md.name, "line": lineno, "src": src, "written": None, "source": None, "status": ""}
            if not toks:
                rec["status"] = "NO NUMBER"
                results.append(rec)
                continue
            p = resolve(path_s)
            if p is None:
                rec.update(written=toks[-1], status="unavailable" if path_s.startswith(("SIDDHANT_WORK/", "getting-started/", "aimo-interp/")) and WORK is None
                           else "MISSING FILE")
                results.append(rec)
                continue
            try:
                if spec == "text":
                    tok = toks[-1]
                    body = p.read_text(encoding="utf-8", errors="replace")
                    ok = tok in body or tok.replace(",", "") in body or tok.replace("\u2212", "-") in body
                    rec.update(written=tok, source="(verbatim)", status="ok" if ok else "MISMATCH")
                else:
                    if p.suffix == ".json":
                        v = lookup_json(json.loads(p.read_text(encoding="utf-8")), spec)
                    elif p.suffix in (".csv", ".jsonl"):
                        v = lookup_csv(p, spec)
                    elif p.suffix == ".tex":
                        v = lookup_tex(p, spec)
                    else:
                        raise ValueError(f"unsupported source type {p.suffix}")
                    v = apply_mod(v, mod)
                    if isinstance(v, list):
                        k = len(v)
                        w = toks[-k:]
                        ok = len(w) == k and all(close(t, float(x)) for t, x in zip(w, v))
                        rec.update(written=", ".join(w), source=", ".join(f"{float(x):g}" for x in v))
                    else:
                        ok = close(toks[-1], float(v))
                        rec.update(written=toks[-1], source=f"{float(v):g}")
                    rec["status"] = "ok" if ok else "MISMATCH"
            except Exception as e:  # noqa: BLE001
                rec.update(written=toks[-1], status=f"ERROR {type(e).__name__}: {e}")
            results.append(rec)
    return results


def main(argv):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    verbose = "-v" in argv
    argv = [a for a in argv if a != "-v"]
    files = [Path(a) for a in argv] or [DOCS / "extended-report.md", ROOT / "README.md"]
    allr = []
    for f in files:
        if f.is_file():
            allr += check_file(f)
    bad = [r for r in allr if r["status"] not in ("ok", "unavailable")]
    unavailable = [r for r in allr if r["status"] == "unavailable"]
    for r in bad + (unavailable if verbose else []):
        print(f"{r['status']:<12} {r['file']}:{r['line']}  wrote {r['written']}  source {r['source']}  <- {r['src']}")
    print(f"\n{len(allr)} sourced numbers: {len(allr) - len(bad) - len(unavailable)} ok, "
          f"{len(unavailable)} unavailable outside the working folder, {len(bad)} problems")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
