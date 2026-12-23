"""The class counts outside the board's cells: the lists, the two searches at small sizes, and the page.

Blocks over a group that is not cyclic, and circulant blocks that are amicable
in pairs (verify/other_counts.py). The lists are checked against the
definitions, against the quadruples printed in the 2009 paper on such groups
and against the board's own Williamson records. Both programs of
research/starter/amicable and both methods of research/starter/abelian/abgs.c
are run where that takes seconds; tools/replay_other_counts.py runs them on
any row of the tables.
"""

import gzip
import itertools
import json
import os
import re
import shutil
import sys
from functools import partial
from math import gcd

import numpy as np
import pytest

from tools import replay_other_counts as replay
from verify import catalogue, other_counts
from verify.common import ROOT, digest, read_json
from verify.equivalence import canonical
from verify.gs_verify import decode_rows

DATA = read_json(ROOT / other_counts.DATA)
AUTOMORPHISMS = {(3, 3): 48, (5, 5): 480, (3, 3, 3): 11232, (3, 9): 108, (3, 3, 5): 192, (7, 7): 2016}


@pytest.fixture(scope="module")
def tables():
    return other_counts.load()


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """The three programs. No length run here has more divisors than 24, for which wt3 is built."""
    work = tmp_path_factory.mktemp("engines")
    return {source.stem: replay.build(source, work, 24) for source in (replay.GROUP_SOURCE, *replay.AMICABLE_SOURCES)}


def canonical_codes(quadruples, n):
    """The least image of every quadruple under the second equivalence, by matrix products.

    With entries 0 and 1, the code of an image of a row under a multiplier, a
    shift and the negation of every second entry is a constant plus the sum of
    w(i) x(i) over the entries of the row x, so one matrix of weights gives
    all images of all rows. The codes are below 2^53, where products of
    floating-point numbers are exact. This shares no code with
    other_counts.images_amicable.
    """
    even = n % 2 == 0
    place = 2.0 ** np.arange(n - 1, -1, -1)
    turns = [(u, s) for u in range(1, n + 1) if gcd(u, n) == 1 for s in range(n)]
    groups = [(u, s, alternate) for u, s in turns for alternate in ((False, True) if even else (False,))]
    weights = np.zeros((2 if even else 1, len(groups), n))
    constant = np.zeros((len(weights), len(groups)))
    for half, by_group in enumerate(weights):
        for g, (u, s, alternate) in enumerate(groups):
            for j in range(n):
                flip = alternate and j % 2 == 1
                # Entry j of the image, before the shift of a single row by n/2, goes to place j + n/2 after it.
                value = place[(j + half * (n // 2)) % n]
                by_group[g, u * (j + s) % n] = -value if flip else value
                constant[half, g] += value if flip else 0
    found = []
    for start in range(0, len(quadruples), 500):
        part = quadruples[start : start + 500]
        rows = np.array([[int(c) for c in f"{x:0{n}b}"] for q in part for x in q], dtype=float)
        codes = [rows @ w.T + c for w, c in zip(weights, constant, strict=True)]
        least = np.min([np.where(c >= place[0], c, 2 * place[0] - 1 - c) for c in codes], axis=0)
        images = np.sort(least.reshape(len(part), 4, len(groups)), axis=1)
        open_ = np.ones((len(part), len(groups)), dtype=bool)
        best = []
        for r in range(4):
            values = np.where(open_, images[:, r], np.inf)
            best.append(values.min(axis=1))
            open_ &= values == best[-1][:, None]
        found += [tuple(int(x) for x in q) for q in zip(*best, strict=True)]
    return found


def test_listed_quadruples_over_groups_are_canonical_and_the_automorphism_groups_are_complete(tables):
    assert [tuple(row["factors"]) for row in tables["groups"]] == list(AUTOMORPHISMS)
    for row in tables["groups"]:
        factors = tuple(row["factors"])
        n = len(other_counts.elements(factors))
        assert len(set(other_counts.automorphisms(factors))) == AUTOMORPHISMS[factors]
        assert round((4 * n - 3) ** 0.5) ** 2 != 4 * n - 3
        for lines in row["lines"].values():
            for line in lines:
                rows = catalogue.parse_line(line, n)
                assert min(other_counts.images_over_group(factors, rows)) == rows


def test_listed_quadruples_with_amicable_blocks_are_canonical(tables):
    for row in tables["amicable"]:
        codes = [tuple(other_counts.encode(word) for word in line.split(" ")) for line in row["lines"]]
        if codes:
            # The lines increase, so no two are equal, and each is the least image of its own class.
            assert canonical_codes(codes, row["n"]) == codes
            for rows in codes[:: max(1, len(codes) // 5)]:
                assert min(other_counts.images_amicable(rows, row["n"])) == rows


def test_symmetric_counts_are_the_classes_of_the_boards_williamson_quadruples(tables):
    for row in tables["amicable"]:
        n = row["n"]
        (census,) = [
            c
            for name in ("order-one-williamson", f"williamson-n{n}")
            if (path := ROOT / f"census/{name}.json").exists() and (c := read_json(path))["n"] == n
        ]
        if "catalogue" in census:
            rows = [catalogue.parse_line(line, n) for line in catalogue.lines(ROOT / census["catalogue"]["path"])]
        else:
            rows = [canonical(decode_rows(read_json(ROOT / f"quadruples/{x}.json"))) for x in census["representatives"]]
        codes = [tuple(other_counts.encode(word) for word in catalogue.format_line(q).split(" ")) for q in rows]
        assert all(0 in other_counts.axes(q, n) for q in codes)
        assert len(set(canonical_codes(codes, n)) if codes else ()) == row["symmetric"], n
        if "published_classes" in census:
            assert census["published_classes"]["count"] == row["symmetric"]
        else:
            assert census["claim_kind"] == "computed-exact" and census["claimed_count"] == len(rows)


# The quadruples printed in Section 5 of djokovic2009supplementary, over the additive groups of the fields of 25, 27 and
# 49 elements: half of each symmetric set of entries -1, as polynomials in x, and whether 0 belongs to the set.
PRINTED = [
    (
        (5, 5),
        [
            ("1, 2, x, 1+x, 2+x, 2+2x", False),
            ("x, 1+x, 1-2x, 2+x, 2-x", True),
            ("1, x, 2x, 2+x, 1+2x", True),
            ("1, 1+x, 1-x, 2-2x", False),
        ],
    ),
    (
        (5, 5),
        [
            ("1, 2, 1+x, 1-2x, 2+x, 2+2x", False),
            ("1, 2, x, 2x, 1+x, 2+2x", False),
            ("1, 2, 2-x, 2-2x", True),
            ("1+x, 1-x, 1+2x, 2+2x", True),
        ],
    ),
    (
        (3, 3, 3),
        [
            ("1, xx, 1+xx, x+xx, x-xx, 1-x-xx", False),
            ("1, 1+xx, x+xx, x-xx, 1+x-xx, 1-x-xx", False),
            ("1, x, xx, 1-xx, x-xx, 1+x-xx", False),
            ("1, x, 1-xx, x-xx", True),
        ],
    ),
    (
        (3, 3, 3),
        [
            ("1, x, 1+x, x+xx, 1+x+xx, 1-x+xx", False),
            ("x, xx, 1+x, 1-xx, x+xx, 1+x-xx", False),
            ("x, xx, x-xx, 1+x+xx, 1-x+xx, xx-x-1", False),
            ("1, x, 1-xx, x-xx", True),
        ],
    ),
    (
        (7, 7),
        [
            ("1, 2, 2x, x+2, 2x+2, 2x-1, 3x+1, 3x-2, 3x+3, 3x-3", True),
            ("2, x, 2x, x+2, x-1, x+3, x-3, 2x+3, 3x+2, 3x+3", True),
            ("2, 2x, x+1, x+3, x-2, 2x-2, 2x+3, 2x-3, 3x-2, 3x-3", True),
            ("3, 3x, x+2, x+3, 2x+1, 2x+3, 3x-1, 3x-2, 3x+3, 3x-3", True),
        ],
    ),
]


def test_the_quadruples_printed_for_these_groups_are_in_the_lists(tables):
    listed = {tuple(row["factors"]): row["lines"]["ssss"] for row in tables["groups"]}
    met = set()
    for factors, blocks in PRINTED:
        index = {g: i for i, g in enumerate(other_counts.elements(factors))}
        rows = []
        for terms, zero in blocks:
            row = [1] * len(index)
            for term in terms.split(", "):
                powers = [0] * len(factors)
                for sign, number, x in re.findall(r"([+-]?)(\d*)(x*)", term):
                    if number or x:
                        powers[len(x)] += int(sign + (number or "1"))
                for s in (1, -1):
                    row[index[tuple(s * a % m for a, m in zip(powers, factors, strict=True))]] = -1
            if zero:
                row[0] = -1
            assert row.count(-1) == 2 * len(terms.split(", ")) + zero
            rows.append(tuple(row[0] * v for v in row))
        other_counts.check_over_group(factors, "ssss", rows)
        met.add((factors, catalogue.format_line(min(other_counts.images_over_group(factors, rows)))))
    assert len(met) == len(PRINTED) and all(line in listed[factors] for factors, line in met)


def test_every_quadruple_over_the_group_of_order_9_by_trying_all_rows(tables):
    factors = (3, 3)
    every = [(1, *rest) for rest in itertools.product((1, -1), repeat=8)]
    rows = {kind: [x for x in every if other_counts.row_type(factors, x) == kind] for kind in "sk"}
    assert len(rows["s"]) == len(rows["k"]) == 16
    sums = {
        x: np.array(
            [sum(a * b for a, b in zip(x, shift(x), strict=True)) for shift in other_counts.shifts(factors)[1:]]
        )
        for kind in rows
        for x in rows[kind]
    }
    (entry,) = [row for row in tables["groups"] if tuple(row["factors"]) == factors]
    for pattern in ("ssss", "ksss", "kkss", "kkks", "kkkk"):
        found = [q for q in itertools.product(*(rows[kind] for kind in pattern)) if not sum(sums[x] for x in q).any()]
        classes = other_counts.classes(found, partial(other_counts.images_over_group, factors))
        assert sorted(map(catalogue.format_line, classes)) == sorted(entry["lines"].get(pattern, []))
    assert entry["ssss"] == 1


def amicable_by_definition(n):
    """Every quadruple of rows with first entry +1 that satisfies the two conditions, each up to order of its rows."""
    rows = np.array([(1, *rest) for rest in itertools.product((1, -1), repeat=n - 1)], dtype=np.int64).reshape(-1, n)
    codes = [other_counts.encode("".join("+" if v > 0 else "-" for v in row)) for row in rows]
    lags = range(1, n // 2 + 1)
    amicable = np.ones((len(rows), len(rows)), dtype=bool)
    for t in lags:
        amicable &= rows @ (np.roll(rows, -t, axis=1) - np.roll(rows, t, axis=1)).T == 0
    # Two autocorrelations add to between -2n and 2n: one digit in base 4n + 1 for each shift.
    paf = sum(((rows * np.roll(rows, -t, axis=1)).sum(axis=1) * (4 * n + 1) ** i for i, t in enumerate(lags)), 0)
    paf = np.broadcast_to(np.asarray(paf, dtype=np.int64), (len(rows),))
    first, second = np.nonzero(np.triu(amicable))
    pairs = {}
    for i, j, key in zip(first.tolist(), second.tolist(), (paf[first] + paf[second]).tolist(), strict=True):
        pairs.setdefault(key, []).append((i, j))
    for key, left in pairs.items():
        for (i, j), (k, m) in itertools.product(left, pairs.get(-key, [])):
            if j <= k and amicable[i, k] and amicable[i, m] and amicable[j, k] and amicable[j, m]:
                yield tuple(codes[x] for x in (i, j, k, m))


@pytest.mark.parametrize("n", range(1, 13))
def test_every_quadruple_with_amicable_blocks_by_trying_all_rows(n, tables):
    found = list(amicable_by_definition(n))
    for rows in found[:200]:
        other_counts.check_amicable(rows, n)
    classes = other_counts.classes(found, partial(other_counts.images_amicable, n=n))
    row = tables["amicable"][n - 1]
    other = sorted(q for q in classes if not other_counts.axes(q, n))
    assert [" ".join(other_counts.decode(x, n) for x in q) for q in other] == row["lines"]
    assert len(classes) - len(other) == row["symmetric"]


@pytest.mark.parametrize("join", [False, True])
@pytest.mark.parametrize(
    ("factors", "patterns"),
    [
        ((3, 3), other_counts.PATTERNS),
        ((5, 5), other_counts.PATTERNS),
        ((3, 9), other_counts.PATTERNS),
        ((3, 3, 3), other_counts.PATTERNS),
    ],
)
def test_the_group_program_finds_the_listed_classes_by_both_methods(factors, patterns, join, tables, built):
    (row,) = [x for x in tables["groups"] if tuple(x["factors"]) == factors]
    n = len(other_counts.elements(factors))
    for pattern in patterns:
        found = replay.group_classes(built["abgs"], factors, pattern, 2, join)
        assert found == {catalogue.parse_line(line, n) for line in row["lines"][pattern]}, pattern


@pytest.mark.parametrize("program", ["wt3", "wt4"])
@pytest.mark.parametrize("n", [3, 4, 9, 12, 16, 18, 20, 21, 24])
def test_the_amicable_programs_find_the_listed_classes(n, program, tables, built):
    # Bins this small make wt4 pass over the rows several times, as it does at the largest orders of the table.
    env = os.environ | {"WT_BINCAP": str(2**n // 200 + 1)}
    found = replay.amicable_classes(built[program], n, 2, env)
    row = tables["amicable"][n - 1]
    other = sorted(q for q in found if not other_counts.axes(q, n))
    assert [" ".join(other_counts.decode(x, n) for x in q) for q in other] == row["lines"]
    assert len(found) - len(other) == row["symmetric"]


def edited(tmp_path, change):
    """A copy of the data file and its lists with one change made, and the digests brought up to date."""
    root = tmp_path / "copy"
    shutil.rmtree(root, ignore_errors=True)
    data = json.loads((ROOT / other_counts.DATA).read_text())
    lists = {
        "groups": (ROOT / data["groups"]["path"]).read_text().splitlines(),
        "amicable": catalogue.lines(ROOT / data["amicable"]["path"]),
    }
    change(data, lists)
    for name, lines in lists.items():
        path = root / data[name]["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        body = "".join(line + "\n" for line in lines).encode()
        path.write_bytes(gzip.compress(body) if path.suffix == ".gz" else body)
        data[name]["sha256"] = digest(path)
    (root / "baselines").mkdir(exist_ok=True)
    (root / other_counts.DATA).write_text(json.dumps(data))
    return root


def test_a_changed_table_or_list_is_rejected(tmp_path):
    def swap(name, i, j):
        def change(data, lists):
            lists[name][i], lists[name][j] = lists[name][j], lists[name][i]

        return change

    def replace(name, i, line):
        return lambda data, lists: lists[name].__setitem__(i, line)

    def flip(name, i):
        def change(data, lists):
            line = lists[name][i]
            lists[name][i] = line[:-1] + ("-" if line[-1] == "+" else "+")

        return change

    def count(name, i, key, by):
        def change(data, lists):
            data[name]["rows"][i][key] += by

        return change

    assert other_counts.load(edited(tmp_path, lambda data, lists: None)) == other_counts.load()
    lines = (ROOT / DATA["groups"]["path"]).read_text().splitlines()
    amicable = catalogue.lines(ROOT / DATA["amicable"]["path"])
    (four,) = [line for line in amicable if len(line.split(" ")[0]) == 4]
    symmetric = "++++ +++- +-++ +-++"
    for change, message in [
        (flip("groups", 0), "not of type|do not add"),
        (flip("amicable", 5), "do not add|not amicable"),
        (swap("groups", 1, 2), "not increasing"),
        (swap("amicable", 1, 2), "not increasing"),
        (replace("groups", 2, lines[1]), "not increasing"),
        (replace("groups", 0, lines[0].replace("ssss", "ksss")), "differs from its list"),
        (replace("groups", 0, lines[0].replace("3x3 ", "9 ")), "no table row"),
        (replace("groups", 0, lines[0].replace(" ", "  ")), "no table row|separated by single spaces"),
        (lambda data, lists: lists["groups"].pop(), "differs from its list"),
        (lambda data, lists: lists["amicable"].pop(), "differs from its list"),
        (lambda data, lists: data["groups"]["rows"].pop(), "not every non-cyclic group"),
        (lambda data, lists: data["amicable"]["rows"].pop(1), "every length from 1"),
        (count("groups", 0, "kkss", 1), "differs from its list"),
        (count("amicable", 3, "not_symmetric", 1), "differs from its list"),
    ]:
        with pytest.raises(ValueError, match=message):
            other_counts.load(edited(tmp_path, change))
    # A quadruple of symmetric rows passes both conditions, and the list of the other classes must not have it.
    codes = tuple(other_counts.encode(word) for word in symmetric.split(" "))
    assert four != symmetric and other_counts.axes(codes, 4)
    root = edited(tmp_path, lambda data, lists: None)
    (root / DATA["groups"]["path"]).write_text("changed\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        other_counts.load(root)


def test_totals_are_the_published_ones_up_to_length_21(tables):
    # The column for Williamson-type equivalence in Table 1 of bennett2026quaternionic.
    published = [1, 1, 1, 2, 1, 1, 2, 3, 4, 2, 1, 5, 4, 5, 4, 18, 4, 28, 6, 24, 7]
    assert [row["symmetric"] + row["not_symmetric"] for row in tables["amicable"][:21]] == published


def test_the_table_agrees_with_the_theorem_on_products_of_two_primes(tables):
    """No class without a symmetric member at an odd prime, or at a product of two that generate each other's units."""

    def generates(a, p):
        return len({pow(a, k, p) for k in range(p - 1)}) == p - 1

    primes = [p for p in range(3, 40, 2) if all(p % q for q in range(3, p, 2))]
    pairs = [(p, q) for p, q in itertools.combinations(primes, 2) if generates(p, q) and generates(q, p)]
    covered = {*primes, *(p * q for p, q in pairs)}
    rows = {row["n"]: row for row in tables["amicable"]}
    assert [n for n in rows if n in covered and rows[n]["not_symmetric"]] == []
    assert [n for n in rows if n % 2 and rows[n]["not_symmetric"]] == [9]
    assert {15, 35} <= covered and not {9, 21, 25, 27, 33} & covered


def test_the_page_links_a_text_file_for_every_count_of_its_lists(tables, tmp_path):
    sys.path.insert(0, str(ROOT / "site"))
    import counts
    from references import Bibliography

    counts.write(tmp_path, lambda title, body, description: f"<h1>{title}</h1>{description}{body}", Bibliography())
    page = (tmp_path / counts.PAGE).read_text()
    files = {path.name: path.read_text().splitlines() for path in (tmp_path / counts.FOLDER).iterdir()}
    links = re.findall(r'<a href="counts/([^"]+)">([\d,]+)</a>', page)
    assert len(links) == len(files) and {name: len(lines) for name, lines in files.items()} == {
        name: int(count.replace(",", "")) for name, count in links
    }
    assert sum(len(lines) for lines in files.values()) == sum(
        sum(row[p] for p in other_counts.PATTERNS) for row in tables["groups"]
    ) + sum(row["not_symmetric"] for row in tables["amicable"])
    for row in tables["amicable"]:
        total = row["symmetric"] + row["not_symmetric"]
        cell = f'<td><a href="cells/n{row["n"]}-williamson.html">{row["symmetric"]:,}</a></td>'
        assert re.search(
            rf"<td>{row['n']}</td><td>{4 * row['n']}</td>{re.escape(cell)}.*?<td>{total:,}</td></tr>", page
        )
    # The one length whose count is not from a search is the one the text explains.
    assert [r["n"] for r in tables["amicable"] if not r["symmetric"] + r["not_symmetric"]] == [counts.BY_THEOREM]
    assert "—" not in page and "[@" not in page and "%" not in page
    # A second build removes files that no longer belong to a count.
    (tmp_path / counts.FOLDER / "old.txt").write_text("")
    counts.write(tmp_path, lambda title, body, description: body, Bibliography())
    assert {path.name for path in (tmp_path / counts.FOLDER).iterdir()} == set(files)
