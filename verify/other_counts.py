"""Class counts outside the board's cells, and the class lists behind them.

baselines/other-counts.json holds two tables. The first counts quadruples of
symmetric and skew rows over the abelian groups of odd order that are not
cyclic. The second counts circulant quadruples whose blocks are amicable in
pairs, split into the classes that contain four symmetric rows and the rest.
The board has no cell for either kind, and its verifier rejects the first.

The lists under evidence/other-counts/ hold one quadruple per class of the
first table and per class of the second that is not symmetric. load() checks
every line against the definition of its kind, in integers, and compares the
number of lines with the table. That the lines are inequivalent is a matter of
canonical forms, which tests/test_other_counts.py recomputes. That no class is
missing rests on the searches; tools/replay_other_counts.py runs them again.
"""

import itertools
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from functools import lru_cache
from math import gcd, prod
from operator import itemgetter
from pathlib import Path
from typing import Any

from verify import catalogue
from verify.common import ROOT, JSONObject, artifact, read_json

DATA = "baselines/other-counts.json"
PATTERNS = ("ssss", "ksss", "kkss")
# The first table has every non-cyclic abelian group of odd order below this one.
GROUP_ORDER_LIMIT = 63

type Element = tuple[int, ...]
type Row = tuple[int, ...]
type Quadruple = tuple[Row, ...]
type Codes = tuple[int, ...]


# Rows over an abelian group. The group Z_m1 x Z_m2 x ... is given by its factors, and the entries of a row follow its
# elements in lexicographic order, so the first entry is the one at 0.


def elements(factors: Element) -> list[Element]:
    return list(itertools.product(*(range(m) for m in factors)))


def add(factors: Element, g: Element, h: Element) -> Element:
    return tuple((a + b) % m for a, b, m in zip(g, h, factors, strict=True))


@lru_cache(maxsize=64)
def shifts(factors: Element) -> list[Callable[[Row], Row]]:
    """For each element g, the map taking a row x to the row whose entry at h is x(g + h)."""
    index = {g: i for i, g in enumerate(elements(factors))}
    return [itemgetter(*(index[add(factors, g, h)] for h in index)) for g in index]


@lru_cache(maxsize=64)
def negation(factors: Element) -> tuple[int, ...]:
    index = {g: i for i, g in enumerate(elements(factors))}
    return tuple(index[tuple(-a % m for a, m in zip(g, factors, strict=True))] for g in index)


@lru_cache(maxsize=64)
def automorphisms(factors: Element) -> list[tuple[int, ...]]:
    """Every automorphism of the group, as the index of the image of each element.

    A homomorphism is fixed by the images of the generators, each of which can
    be any element whose order divides that of the generator.
    """
    index = {g: i for i, g in enumerate(elements(factors))}
    fits = [[x for x in index if all(m * a % f == 0 for a, f in zip(x, factors, strict=True))] for m in factors]
    found = []
    for images in itertools.product(*fits):
        image = tuple(
            index[tuple(sum(a * x[k] for a, x in zip(g, images, strict=True)) % f for k, f in enumerate(factors))]
            for g in index
        )
        if len(set(image)) == len(index):
            found.append(image)
    return found


def row_type(factors: Element, x: Row) -> str:
    """s for a symmetric row, k for a skew one, and an empty string for any other."""
    if x[0] != 1:
        return ""
    pairs = [(x[i], x[j]) for i, j in enumerate(negation(factors)) if i]
    return "s" if all(a == b for a, b in pairs) else "k" if all(a == -b for a, b in pairs) else ""


def check_over_group(factors: Element, pattern: str, rows: Quadruple) -> None:
    n = prod(factors)
    if len(rows) != 4 or any(len(x) != n or set(x) - {1, -1} for x in rows):
        raise ValueError("a quadruple is four rows of signs, one for each element of the group")
    if [row_type(factors, x) for x in rows] != list(pattern):
        raise ValueError(f"the rows are not of type {pattern}")
    for shift in shifts(factors)[1:]:
        if sum(a * b for x in rows for a, b in zip(x, shift(x), strict=True)):
            raise ValueError("the autocorrelations do not add to zero")


def images_over_group(factors: Element, rows: Quadruple) -> Iterator[Quadruple]:
    """The quadruples equivalent to this one, each row the lesser of x(g) and x(-g).

    The rows are given with the skew ones first. So are those of an image, and
    each kind is sorted.
    """
    back = itemgetter(*negation(factors))
    pairs = [(x, back(x)) for x in rows]
    skew = sum(row_type(factors, x) == "k" for x in rows)
    for image in automorphisms(factors):
        carry = itemgetter(*image)
        carried = [min(carry(x), carry(y)) for x, y in pairs]
        yield (*sorted(carried[:skew]), *sorted(carried[skew:]))


# Circulant blocks. A row of length n is an integer of n bits, the first entry in the highest bit and 1 for +1, so that
# integers compare as the rows do.


def encode(signs: str) -> int:
    return int(signs.replace("+", "1").replace("-", "0"), 2)


def decode(code: int, n: int) -> str:
    return f"{code:0{n}b}".replace("1", "+").replace("0", "-")


def rotate(x: int, t: int, n: int) -> int:
    """The row whose entry j is entry j + t of x."""
    return ((x << t) | (x >> (n - t))) & ((1 << n) - 1)


def check_amicable(rows: Codes, n: int) -> None:
    """Four circulant blocks with autocorrelations adding to zero, every two of them amicable.

    The product X Yᵀ of two circulant matrices has the entry R(i - k) in row i
    and column k, where R(t) is the sum of x(j) y(j + t), so X Yᵀ = Y Xᵀ says
    that R(t) = R(-t). Entries that differ number (n - R(t)) / 2.
    """
    for t in range(1, n // 2 + 1):
        if sum((x ^ rotate(x, t, n)).bit_count() for x in rows) != 2 * n:
            raise ValueError("the autocorrelations do not add to zero")
        for x, y in itertools.combinations(rows, 2):
            if (x ^ rotate(y, t, n)).bit_count() != (x ^ rotate(y, n - t, n)).bit_count():
                raise ValueError("two of the blocks are not amicable")


def axes(rows: Codes, n: int) -> list[int]:
    """The shifts, common to the four rows, after which every row is symmetric.

    For even n the shift of a single row by n/2 changes nothing here, since a
    row that is symmetric about one entry is symmetric about the opposite one.
    """
    back = [int(f"{x:0{n}b}"[::-1], 2) for x in rows]
    # Entry j of the reversed row is entry n - 1 - j of x, so x(s + j) = x(s - j) for all j is a rotation by 2s + 1.
    return [s for s in range(n) if all(x == rotate(y, (-2 * s - 1) % n, n) for x, y in zip(rows, back, strict=True))]


@lru_cache(maxsize=4)
def units(n: int) -> list[Callable[[str], tuple[str, ...]]]:
    return [itemgetter(*(u * j % n for j in range(n))) for u in range(1, n + 1) if gcd(u, n) == 1]


def images_amicable(rows: Codes, n: int) -> Iterator[Codes]:
    """The quadruples equivalent to this one, with rows sorted and each row the least of its own images.

    The images of a single row are its negative and, for even n, its shift by
    n/2 and the negative of that. Shifts, multipliers and, for even n, the
    negation of every second entry act on the four rows together.
    """
    full = (1 << n) - 1
    top = 1 << (n - 1)
    alternate = sum(1 << (n - 1 - j) for j in range(1, n, 2))
    for carry in units(n):
        carried = [int("".join(carry(f"{x:0{n}b}")), 2) for x in rows]
        for s in range(n):
            shifted = [rotate(x, s, n) for x in carried]
            for flip in (0, alternate) if n % 2 == 0 else (0,):
                image = []
                for x in shifted:
                    y = x ^ flip
                    options = (y, rotate(y, n // 2, n)) if n % 2 == 0 else (y,)
                    image.append(min(z if z & top else z ^ full for z in options))
                yield tuple(sorted(image))


def classes[T: tuple[Any, ...]](quadruples: Iterable[T], images: Callable[[T], Iterator[T]]) -> set[T]:
    """The canonical form, which is the least image, of every class among the quadruples."""
    seen: set[T] = set()
    found: set[T] = set()
    for q in quadruples:
        orbit = images(q)
        # One image is enough to tell whether the class was met before, since the images of its members are the same.
        first = next(orbit)
        if first not in seen:
            whole = {first, *orbit}
            seen |= whole
            found.add(min(whole))
    return found


# The data file.


def noncyclic_groups(limit: int = GROUP_ORDER_LIMIT) -> list[Element]:
    """The abelian groups of odd order below the limit that are not cyclic, by order and then by factors.

    Each is written with prime-power factors, the powers of one prime together
    and increasing.
    """

    def partitions(k: int, least: int = 1) -> Iterator[tuple[int, ...]]:
        if k == 0:
            yield ()
        for first in range(least, k + 1):
            for rest in partitions(k - first, first):
                yield (first, *rest)

    found = []
    for n in range(3, limit, 2):
        powers, m, p = [], n, 3
        while m > 1:
            k = 0
            while m % p == 0:
                m, k = m // p, k + 1
            if k:
                powers.append([tuple(p**e for e in part) for part in partitions(k)])
            p += 2
        groups = [tuple(itertools.chain(*parts)) for parts in itertools.product(*powers)]
        found += sorted(g for g in groups if len(g) > len(powers))
    return found


def group_name(factors: Iterable[int]) -> str:
    return "x".join(str(m) for m in factors)


def signs(line: str) -> list[str]:
    words = line.split(" ")
    if len(words) != 4 or len({len(w) for w in words}) != 1 or set(line) - {"+", "-", " "}:
        raise ValueError("a line is four sign strings of one length separated by single spaces")
    return words


def group_lines(root: Path, data: JSONObject) -> dict[tuple[Element, str], list[str]]:
    """The lines of the first list by group and type; each names both before its four rows."""
    known = {group_name(row["factors"]): tuple(row["factors"]) for row in data["rows"]}
    found: dict[tuple[Element, str], list[str]] = {}
    for line in artifact(root, data).read_text().splitlines():
        name, pattern, rest = line.split(" ", 2)
        if name not in known or pattern not in PATTERNS:
            raise ValueError(f"{data['path']}: no table row for {name} {pattern}")
        found.setdefault((known[name], pattern), []).append(rest)
    return found


def amicable_lines(root: Path, data: JSONObject) -> dict[int, list[str]]:
    """The lines of the second list by length of the rows."""
    found: dict[int, list[str]] = {}
    for line in catalogue.lines(artifact(root, data)):
        found.setdefault(len(signs(line)[0]), []).append(line)
    return found


def load(root: Path = ROOT) -> JSONObject:
    """Check the data file and every line of its lists, and return the tables with their lines.

    Raises ValueError if a group is missing from the first table, if a line
    fails its definition, if lines are repeated or out of order, or if the
    number of lines differs from the table.
    """
    data = read_json(root / DATA)
    groups, amicable = data["groups"], data["amicable"]
    if [tuple(row["factors"]) for row in groups["rows"]] != noncyclic_groups():
        raise ValueError("other-counts: the first table is not every non-cyclic group of odd order in its range")
    over = group_lines(root, groups)
    counts = Counter({key: len(lines) for key, lines in over.items()})
    for row in groups["rows"]:
        for pattern in PATTERNS:
            if counts[tuple(row["factors"]), pattern] != row[pattern]:
                raise ValueError(f"other-counts: {group_name(row['factors'])} {pattern} differs from its list")
    for (factors, pattern), lines in over.items():
        rows = [tuple(tuple(catalogue.SIGN[c] for c in word) for word in signs(line)) for line in lines]
        for quadruple in rows:
            check_over_group(factors, pattern, quadruple)
        if any(a >= b for a, b in itertools.pairwise(rows)):
            raise ValueError(f"other-counts: the lines of {group_name(factors)} {pattern} are not increasing")
    if [row["n"] for row in amicable["rows"]] != list(range(1, len(amicable["rows"]) + 1)):
        raise ValueError("other-counts: the second table must have every length from 1")
    by_length = amicable_lines(root, amicable)
    if {n: len(lines) for n, lines in by_length.items()} != {
        row["n"]: row["not_symmetric"] for row in amicable["rows"] if row["not_symmetric"]
    }:
        raise ValueError("other-counts: the second table differs from its list")
    for n, lines in by_length.items():
        codes = [tuple(encode(word) for word in signs(line)) for line in lines]
        for quad in codes:
            check_amicable(quad, n)
            if axes(quad, n):
                raise ValueError(f"other-counts: a listed quadruple of length {n} is equivalent to a symmetric one")
        if any(a >= b for a, b in itertools.pairwise(codes)):
            raise ValueError(f"other-counts: the lines of length {n} are not increasing")
    return {
        "groups": [
            {**row, "lines": {p: over.get((tuple(row["factors"]), p), []) for p in PATTERNS}} for row in groups["rows"]
        ],
        "amicable": [{**row, "lines": by_length.get(row["n"], [])} for row in amicable["rows"]],
    }
