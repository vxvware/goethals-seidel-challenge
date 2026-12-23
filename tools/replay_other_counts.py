"""Search one row of the tables of other-counts.html again and compare its classes with the stored ones.

    uv run python tools/replay_other_counts.py group 5,5
    uv run python tools/replay_other_counts.py amicable 24 --threads 4

A group is given by its factors as in baselines/other-counts.json. The tool
builds research/starter/abelian/abgs.c and searches each of the three types by
both of its methods. On two threads 3,3,5 takes about 20 minutes and 7,7 about
two and a half hours, nearly all of it in the second method. For amicable
blocks the tool builds the two programs of research/starter/amicable and runs
both up to n = 33, where wt3.c needs about 6 GB, and wt4.c alone above that. On
four threads n = 34 takes about 15 minutes, and n = 36 takes hours and 10 GB.
"""

import argparse
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from verify import other_counts
from verify.catalogue import parse_line
from verify.common import ROOT
from verify.other_counts import Codes, Element, Quadruple

STARTER = ROOT / "research/starter"
GROUP_SOURCE = STARTER / "abelian/abgs.c"
AMICABLE_SOURCES = (STARTER / "amicable/wt3.c", STARTER / "amicable/wt4.c")
BOTH_THROUGH = 33


def build(source: Path, work: Path, n: int) -> Path:
    """Compile a program for rows of length n.

    The records of wt3 have one place for each divisor of n above 2. Its
    memory depends on that number, so it is set to what n needs.
    """
    binary = work / source.stem
    size = [f"-DMAXC={sum(n % d == 0 for d in range(3, n + 1))}"] if source.stem == "wt3" else []
    command = ["gcc", "-O3", "-march=native", "-fopenmp", *size, str(source), "-lm", "-o", str(binary)]
    subprocess.run(command, check=True)
    return binary


def group_classes(binary: Path, factors: Element, pattern: str, threads: int, join: bool) -> set[Quadruple]:
    """The classes one run of abgs finds, in canonical form.

    The program numbers the elements with the first factor varying fastest, so
    the factors go to it in reverse order, which makes its rows follow the
    elements in lexicographic order.
    """
    out = binary.parent / "group.txt"
    command = [str(binary), pattern, ",".join(str(m) for m in reversed(factors)), str(out), str(threads)]
    subprocess.run([*command, *(["mitm"] if join else [])], check=True, capture_output=True)
    n = len(other_counts.elements(factors))
    found = [parse_line(line, n) for line in out.read_text().splitlines()]
    for rows in found:
        other_counts.check_over_group(factors, pattern, rows)
    return other_counts.classes(found, partial(other_counts.images_over_group, factors))


def amicable_classes(binary: Path, n: int, threads: int, env: dict[str, str] | None = None) -> set[Codes]:
    """The classes one run of wt3 or wt4 finds, in canonical form.

    A row is written in hexadecimal with bit j set where entry j is -1.
    """
    out = binary.parent / "amicable.txt"
    subprocess.run([str(binary), str(n), str(out), str(threads)], check=True, capture_output=True, env=env)
    full = (1 << n) - 1
    quadruples = {
        tuple(int(f"{int(word, 16) ^ full:0{n}b}"[::-1], 2) for word in line.split())
        for line in out.read_text().splitlines()
    }
    for rows in quadruples:
        other_counts.check_amicable(rows, n)
    return other_counts.classes(quadruples, partial(other_counts.images_amicable, n=n))


def report(name: str, found: int, same: bool) -> bool:
    print(f"{name}: {found} classes, {'as stored' if same else 'DIFFERENT from the stored ones'}")
    return same


def replay_group(factors: Element, threads: int, work: Path) -> Iterable[bool]:
    row = next((r for r in other_counts.load()["groups"] if tuple(r["factors"]) == factors), None)
    if row is None:
        raise SystemExit(f"{factors} is not a row of the first table")
    n = len(other_counts.elements(factors))
    binary = build(GROUP_SOURCE, work, n)
    for pattern in other_counts.PATTERNS:
        stored = {parse_line(line, n) for line in row["lines"][pattern]}
        for join in (False, True):
            found = group_classes(binary, factors, pattern, threads, join)
            yield report(
                f"{pattern}, {'by joining pairs' if join else 'by linear equations'}", len(found), found == stored
            )


def replay_amicable(n: int, threads: int, work: Path) -> Iterable[bool]:
    row = next((r for r in other_counts.load()["amicable"] if r["n"] == n), None)
    if row is None or n < 3:
        raise SystemExit("the programs search the rows of the second table from n = 3")
    stored = {tuple(other_counts.encode(word) for word in line.split(" ")) for line in row["lines"]}
    for source in AMICABLE_SOURCES if n <= BOTH_THROUGH else AMICABLE_SOURCES[1:]:
        found = amicable_classes(build(source, work, n), n, threads)
        other = {rows for rows in found if not other_counts.axes(rows, n)}
        same = other == stored and len(found) - len(other) == row["symmetric"]
        yield report(f"{source.name}, {len(found) - len(other)} symmetric", len(found), same)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("table", choices=("group", "amicable"))
    p.add_argument("row", help="the factors of the group, such as 5,5, or n")
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        if a.table == "group":
            results = list(replay_group(tuple(int(m) for m in a.row.split(",")), a.threads, Path(folder)))
        else:
            results = list(replay_amicable(int(a.row), a.threads, Path(folder)))
    raise SystemExit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
