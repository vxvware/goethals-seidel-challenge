"""Show that best_hkt2_dump.c is best_hkt2.c plus #ifdef DUMP blocks only.

Removes every ``#ifdef DUMP`` ... ``#endif`` block (they are not nested and
carry no ``#else``) from the dump copy and compares the rest, byte for byte,
with the pinned engine.  Exit status 0 iff they are equal.

    uv run python research/starter/best/checks/check_dump_copy.py
"""

import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PINNED_SHA256 = "c92201bcc3577c2743d8f9a79bb89f5980145d2b8fb1266867a216a2e7d6d141"


def strip_dump(lines: list[str]) -> list[str]:
    out: list[str] = []
    inside = False
    for ln in lines:
        s = ln.strip()
        if s == "#ifdef DUMP":
            if inside:
                raise SystemExit("nested #ifdef DUMP")
            inside = True
            continue
        if inside:
            if s.startswith(("#if", "#else", "#elif")):
                raise SystemExit(f"preprocessor line inside a DUMP block: {s}")
            if s == "#endif":
                inside = False
            continue
        out.append(ln)
    if inside:
        raise SystemExit("unterminated #ifdef DUMP")
    return out


def main() -> int:
    pinned = (HERE.parent / "best_hkt2.c").read_bytes()
    sha = hashlib.sha256(pinned).hexdigest()
    if sha != PINNED_SHA256:
        print(f"best_hkt2.c sha256 {sha} is not the pinned {PINNED_SHA256}")
        return 1
    dump = (HERE / "best_hkt2_dump.c").read_text().splitlines(keepends=True)
    stripped = "".join(strip_dump(dump)).encode()
    blocks = sum(1 for ln in dump if ln.strip() == "#ifdef DUMP")
    if stripped != pinned:
        print("best_hkt2_dump.c without its DUMP blocks differs from best_hkt2.c")
        return 1
    print(f"best_hkt2_dump.c = best_hkt2.c (sha256 {sha}) plus {blocks} #ifdef DUMP blocks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
