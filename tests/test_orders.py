"""The table of Hadamard, skew-Hadamard, and symmetric Hadamard orders: its data file and grid columns."""

import copy
import json
import re
import sys

import pytest

from verify import census_engine
from verify.board import load, summary
from verify.common import BOARD_MAX_N, EVEN_TRACKS, ROOT, TRACKS, read_json

sys.path.insert(0, str(ROOT / "site"))
from test_site import gs_array, site_build

import orders
import propus
import symmetric
import twisted
from references import Bibliography


@pytest.fixture(scope="module")
def board():
    return load(reproduce=False)


@pytest.fixture(scope="module")
def data():
    return orders.load_data()


@pytest.fixture(scope="module")
def states(board, data):
    return orders.table(data, board[1])


@pytest.fixture(scope="module")
def pages(board, data, states, tmp_path_factory):
    """The order pages, written once: each found matrix has its rows checked when its page is written."""
    import skew

    out = tmp_path_factory.mktemp("pages")
    site_build().write_order_pages(out, states, skew.chosen_entries(states))
    return out


def cells(markup):
    """(class, type, order, state, text) of every order cell in a piece of HTML."""
    return re.findall(
        r'<td class="([^"]*)" data-type="([a-z-]+)" data-order="(\d+)" data-state="([a-z]+)"'
        r"[^>]*><(?:a|span) [^>]*><span>([^<]*)</span>",
        markup,
    )


def open_skew_row(board, states):
    """The least n whose skew cell is open on the board while order 4n has a stored skew-Hadamard matrix."""
    unresolved = {c["n"] for c in summary(*board)["cells"] if (c["stratum"], c["status"]) == ("skew-sds", "unresolved")}
    return min(n for n in unresolved if states[4 * n]["skew-hadamard"]["state"] == "verified")


def test_data_file_is_consistent(data):
    bib = Bibliography()
    orders.validate(data, bib)
    in_range = set(orders.in_range(data))
    assert min(in_range) == 4 and max(in_range) >= 1000
    assert all(o % 4 == 0 for o in in_range)
    for t in data["types"].values():
        since = [o for record in t["since"] for o in record["orders"]]
        # No order is both open and settled, and every listed order is one or the other.
        assert not set(t["open"]) & set(since)
        assert sorted(t["open"] + since) == t["listed_open"]
        assert set(t["listed_open"]) <= in_range
        for record in t["since"]:
            assert set(record["sources"]) <= set(bib.entries)
            assert re.fullmatch(r"\d{4}-\d\d-\d\d", record["date"])
    for key, source in data["sources"].items():
        assert key in bib.entries
        assert re.fullmatch(r"\d{4}-\d\d-\d\d", source["as_of"])
    # A skew-Hadamard matrix is a Hadamard matrix, so an order cannot be open
    # for Hadamard matrices alone.
    assert set(data["types"]["hadamard"]["open"]) <= set(data["types"]["skew-hadamard"]["open"])


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d["types"]["hadamard"]["open"].append(668),
        lambda d: d["types"]["skew-hadamard"]["open"].remove(404),
        lambda d: d["types"]["skew-hadamard"]["listed_open"].append(1202),
        lambda d: d["types"]["skew-hadamard"]["known_sources"].append("nobody1900nothing"),
        lambda d: d["types"]["skew-hadamard"]["since"][2].update(sources=[]),
        lambda d: d["sources"].pop("kishan2026skew"),
    ],
)
def test_inconsistent_data_is_rejected(data, change):
    broken = copy.deepcopy(data)
    change(broken)
    with pytest.raises(ValueError):
        orders.validate(broken, Bibliography())


def test_board_records_match_the_board_and_the_gap_baseline(board, data, states):
    gaps = read_json(ROOT / "baselines/skew-gaps.json")
    filled = {x["order"]: sorted(x["entry_ids"]) for x in gaps["filled_on_board"]}
    recorded = {
        order: sorted(record["entry_ids"])
        for record in data["types"]["skew-hadamard"]["since"]
        if record["status"] == "board"
        for order in record["orders"]
    }
    assert recorded == filled
    assert set(gaps["orders"]) <= set(data["types"]["skew-hadamard"]["listed_open"])
    assert states[356]["skew-hadamard"]["state"] == "board"
    assert states[356]["skew-hadamard"]["listed_open"]
    # The board may hold further quadruples of this order before the baselines list them.
    assert {"n89-b2a223b0fb7500feb95f", "n89-eec2e43c042090883c04"} <= set(states[356]["skew-hadamard"]["entries"])
    assert states[476]["skew-hadamard"]["state"] == "board"
    missing = copy.deepcopy(data)
    missing["types"]["skew-hadamard"]["since"][0]["entry_ids"] = ["n89-0000"]
    with pytest.raises(ValueError, match="does not hold"):
        orders.table(missing, board[1])


def test_every_board_entry_appears_as_held(board, states):
    seen = {name: set() for name in orders.TYPES}
    for x in board[1].values():
        if x["type"] != "quadruple":
            continue
        order = 4 * x["n"]
        assert states[order]["hadamard"]["state"] == "board", x["id"]
        seen["hadamard"].add(order)
        if "skew-sds" in x["tracks"]:
            assert states[order]["skew-hadamard"]["state"] == "board", x["id"]
            seen["skew-hadamard"].add(order)
        if symmetric.form(x["canonical_rows"]):
            assert states[order][orders.SYMMETRIC]["state"] == "board", x["id"]
            seen[orders.SYMMETRIC].add(order)
    for name in orders.TYPES:
        held = {o for o, s in states.items() if s[name]["state"] == "board"}
        assert held == seen[name]
        # A quadruple with a skew block has odd n.
        assert all(o <= 4 * BOARD_MAX_N and (name != "skew-hadamard" or o % 8 == 4) for o in held)


def test_states_follow_the_data_file(data, states):
    for name in orders.TYPES:
        t = data["types"][name]
        is_open = [o for o, s in states.items() if s[name]["state"] == "open"]
        assert is_open == t["open"]
        since = {o for record in t["since"] if record["status"] == "reported" for o in record["orders"]}
        # No order is shown as reported: an announced Hadamard order is known, and a
        # skew-Hadamard order has a checked matrix file.
        assert not [o for o, s in states.items() if s[name]["state"] == "reported"]
        if name == "hadamard":
            # An announced order the board later fills with an entry shows as "board".
            assert since <= {o for o, s in states.items() if s[name]["state"] in ("known", "board")}
        if name == orders.SYMMETRIC:
            assert {s[name]["state"] for s in states.values()} == {"board", "known", "open"}
        if name == "skew-hadamard":
            assert {s[name]["state"] for s in states.values()} == {"board", "verified", "open"}
            # A reported order the board later fills with an entry shows as "board".
            assert since <= {o for o, s in states.items() if s[name]["state"] in ("verified", "board")}
    # Orders the board does not hold. Use even n, where no quadruple has a skew block, so
    # that a new board entry cannot turn one into "board".
    assert states[536]["skew-hadamard"]["state"] == "verified"
    assert states[544]["skew-hadamard"]["state"] == "verified"
    assert states[712]["skew-hadamard"]["state"] == "verified"
    # A stored skew-Hadamard matrix is a Hadamard matrix of the same order, which shows where the
    # board has no quadruple.
    stored = {x["order"] for x in json.loads((ROOT / "baselines/skew-matrices.json").read_text())["matrices"]}
    held = {o for o, s in states.items() if s["hadamard"]["state"] == "board"}
    assert stored & set(states) - held
    assert all(states[o]["hadamard"]["state"] == "verified" for o in stored & set(states) - held)
    assert states[404]["skew-hadamard"]["state"] == "open"
    assert states[668]["hadamard"]["state"] == "known"
    assert states[596]["hadamard"]["state"] == "known"
    # An order that is neither open nor held needs a stored matrix.
    with pytest.raises(ValueError, match="no stored matrix of order 4,"):
        orders.table(data, {}, stored=[])


def test_doubled_board_matrices_are_skew_hadamard(board, data):
    """The doubling construction applied to the board's matrices of orders 356 and 476."""
    import numpy as np

    display_rows = site_build().display_rows
    (record,) = [x for x in data["types"]["skew-hadamard"]["since"] if "doubles" in x]
    assert record["orders"] == [2 * o for o in record["doubles"]]
    held = orders.board_holdings(board[1])
    for order in record["doubles"]:
        rows, _ = display_rows(board[1][held[order]["skew-hadamard"][0]])
        h = gs_array(rows)
        s = h - np.eye(order, dtype=int)
        one = np.eye(order, dtype=int)
        double = np.block([[s + one, s + one], [s - one, -s + one]])
        m = 2 * order
        assert np.array_equal(double + double.T, 2 * np.eye(m, dtype=int))
        assert np.array_equal(double @ double.T, m * np.eye(m, dtype=int))


def test_stored_doublings_are_rebuilt_from_their_board_entries(board):
    """The stored matrices of origin board are the doubling [[H, H], [-H^T, H^T]] of the entry's array."""
    import hashlib
    import lzma

    import skew

    display_rows = site_build().display_rows
    records = [x for x in orders.load_matrices()["matrices"] if x["origin"] == "board"]
    assert [x["order"] for x in records] == [712, 952]
    for x in records:
        assert x["generated"] == f"doubling of board entry {x['entry']}"
        rows, _ = display_rows(board[1][x["entry"]])
        h = skew.gs_array(rows)
        ht = [list(column) for column in zip(*h, strict=True)]
        double = [row + row for row in h] + [[-v for v in row] + row for row in ht]
        text = skew.matrix_text(double).encode()
        assert len(double) == x["order"] and hashlib.sha256(text).hexdigest() == x["sha256"]
        assert lzma.decompress((ROOT / x["file"]).read_bytes()) == text


# The 8-Williamson array, transcribed from the paper cited as kotsireas2008new.
WILLIAMSON8 = """
A -B -C -D -E -F -G -H
B  A -D  C -F  E  H -G
C  D  A -B -G -H  E  F
D -C  B  A -H  G -F  E
E  F  G  H  A -B -C -D
F -E  H -G  B  A  D -C
G -H -E  F  C -D  A  B
H  G -F -E  D  C -B  A
"""


def found_record(data):
    stored = orders.validate_matrices(orders.load_matrices(), data, Bibliography())
    found = [x for x in stored.values() if x["origin"] == "found" and x["array"] == "williamson8"]
    assert [x["order"] for x in found] == [808, 3352]
    return found[0]


def test_found_matrix_is_the_array_of_its_rows(data):
    """The stored matrix of order 808 is the 8-Williamson array of the eight rows of its record."""
    import lzma

    import numpy as np

    import skew

    x = found_record(data)
    since = [s for s in data["types"]["skew-hadamard"]["since"] if s["status"] == "found"]
    assert [s["orders"] for s in since] == [[808], [856]]
    assert (since[0]["date"], since[0]["sources"]) == (x["date"], x["sources"])
    text = lzma.decompress((ROOT / x["file"]).read_bytes()).decode()
    assert skew.found_text(x) == text == skew.stored_text(x, check=False)
    # The same array from the matrices of the paper: T is the cyclic shift, R the back
    # diagonal, a block is a polynomial in T, and the symmetric blocks are multiplied by R.
    v = x["parameters"]["v"]
    one = np.eye(v, dtype=int)
    shift, back = np.roll(one, 1, axis=1), one[::-1]
    assert shift[0, 1] == shift[v - 1, 0] == 1 and back[0, v - 1] == 1
    powers = [np.linalg.matrix_power(shift, k) for k in range(v)]
    rows = [[1 if c == "+" else -1 for c in line] for line in x["rows"]]
    poly = [sum(c * power for c, power in zip(row, powers, strict=True)) for row in rows]
    blocks = [poly[0]] + [sign * (m @ back) for sign, m in zip(x["block_signs"][1:], poly[1:], strict=True)]
    names = dict(zip("ABCDEFGH", blocks, strict=True))
    pattern = [line.split() for line in WILLIAMSON8.strip().splitlines()]
    numbered = [[("ABCDEFGH".index(e[-1]) + 1) * (-1 if e[0] == "-" else 1) for e in band] for band in pattern]
    assert numbered == [list(band) for band in skew.WILLIAMSON8]
    w = np.block([[-names[e[1]] if e[0] == "-" else names[e] for e in band] for band in pattern])
    assert skew.matrix_text(w.tolist()) == text
    # What the paper asks of the blocks, and what the record says of the rows.
    assert np.array_equal(blocks[0] + blocks[0].T, 2 * one)
    assert all(np.array_equal(m, m.T) for m in blocks[1:])
    assert np.array_equal(sum(m @ m.T for m in blocks), 8 * v * one)
    assert [sum(row) for row in rows] == x["row_sums"] == [1, 1, 1, 19, 21, 1, 1, 1]
    assert x["multiplier"] == {"generator": 36, "order": 5} and pow(36, 5, v) == 1
    assert all(row[36 * j % v] == row[j] for row in rows for j in range(v))


def test_order_3352_is_the_eight_block_array_of_its_rows(board, data, states, tmp_path, pages):
    """The found matrix of order 3352 has no stored file: it is the 8-Williamson array of the rows of its record."""
    import hashlib

    import numpy as np
    from test_site import SLUGS, visible

    import skew

    x = above_records(data)[3352]
    rows, v = x["rows"], 419
    assert "file" not in x and x["array"] == "williamson8" and x["sources"] == ["kotsireas2008new"]
    assert not (ROOT / "matrices/skew/skew-3352.txt.xz").exists() and 3352 not in orders.in_range(data)
    text = skew.stored_text(x, check=False)
    assert text == skew.found_text(x) and hashlib.sha256(text.encode()).hexdigest() == x["sha256"]
    # The same array from the matrices of the paper: a block is a polynomial in the cyclic shift T,
    # whose entry (i, j) is the coefficient of T^(j - i), and the symmetric blocks are multiplied by R.
    values = np.array([[1 if c == "+" else -1 for c in line] for line in rows], dtype=np.float32)
    one = np.eye(v, dtype=np.float32)
    back = one[::-1]
    j, i = np.meshgrid(np.arange(v), np.arange(v))
    poly = [row[(j - i) % v] for row in values]
    shift = np.roll(one, 1, axis=1)
    assert all(
        np.array_equal(np.linalg.matrix_power(shift, k), ((j - i) % v == k).astype(np.float32)) for k in (1, 5, 418)
    )
    blocks = [poly[0]] + [sign * (m @ back) for sign, m in zip(x["block_signs"][1:], poly[1:], strict=True)]
    names = dict(zip("ABCDEFGH", (m.astype(np.int8) for m in blocks), strict=True))
    w = block_matrix(WILLIAMSON8, names)
    assert w.shape == (3352, 3352) and as_text(w) == text.encode()
    # Entries are 1 and -1 and the order is below 2^24, so the float32 products are exact integers.
    h = w.astype(np.float32)
    identity = np.eye(3352, dtype=np.float32)
    assert np.array_equal(h + h.T, 2 * identity) and np.array_equal(h @ h.T, 3352 * identity)
    del h, identity
    # What the paper asks of the blocks, and what the record says of the rows.
    assert np.array_equal(blocks[0] + blocks[0].T, 2 * one) and all(np.array_equal(m, m.T) for m in blocks[1:])
    assert np.array_equal(sum(m @ m.T for m in blocks), 8 * v * one)
    sums = [int(row.sum()) for row in values]
    assert sums == x["row_sums"] == [1, 21, 21, 21, 21, 23, 23, 23] and sum(t * t for t in sums) == 3352
    assert x["block_signs"] == [1, -1, -1, -1, -1, -1, -1, -1]
    assert x["multiplier"] == {"generator": 13, "order": 11}
    assert pow(13, 11, v) == 1 and 13 % v != 1 and all(v % p for p in range(2, 21))
    assert all(line[13 * k % v] == line[k] for line in rows for k in range(v))
    assert [line[0] for line in rows] == list("+----+++")
    # The arithmetic of the note.
    assert (3351, 1675, 837, 3352) == (3 * 1117, 5**2 * 67, 3**3 * 31, 2**3 * 419)
    tmp_path = pages
    page = (tmp_path / "orders/skew-3352.html").read_text()
    seen = visible(page)
    assert "Order 3352 is above the range of the board, which has a row for every order up to 1200" in seen
    assert "Construction: 8-Williamson array, v = 419, Z_419" in seen
    assert "eight rows of length 419, not a Goethals–Seidel quadruple, and the order is above the board's range" in seen
    assert "in order, each multiplied by −1" in seen and "here rows 2, 3, 4 and 5 begin with −1" in seen
    assert "the subgroup of order 11 generated by 13" in seen
    assert "The row sums are 1, 21, 21, 21, 21, 23, 23, 23, and their squares add to 3352." in seen
    assert "524,288 rows of skew type, and 92,378 symmetric rows for each of the row sums 21 and 23" in seen
    assert "a sample and not a census" in seen and "share the seven symmetric rows" in seen
    assert (
        "The repository holds the eight rows and the sha256 of the matrix file, not the file, which is 11.2 MB" in seen
    )
    assert "compares it with the stored file" not in seen
    assert "rests on the exact check of the build" in seen
    assert "which gives t = 4 for m = 419, while 3352 = 2³ × 419" in seen
    assert "3351 = 3 × 1117, 1675 = 5² × 67 and 837 = 3³ × 31 are not prime powers" in seen
    assert (
        "The result has not been reviewed." in seen and "is not a proof that no published construction applies" in seen
    )
    assert 'href="../matrices/skew-3352.txt" download' in page and all(line in page for line in rows)
    assert not re.search(SLUGS, seen) and "—" not in seen and "[@" not in seen and "to our knowledge" not in seen
    # The page of order 808, whose matrix is a stored file, keeps its wording.
    old = visible((tmp_path / "orders/skew-808.html").read_text())
    assert "compares it with the stored file" in old and "above the board's range" not in old


def test_order_856_is_the_bordered_array_of_its_rows(board, data, states, blocks, pages):
    """Order 856, which the cited lists give without a matrix: the stored file, its rows, the grid cell and the page."""
    import hashlib
    import lzma
    import math

    import numpy as np
    from test_site import SLUGS, visible

    import skew

    stored = orders.validate_matrices(orders.load_matrices(), data, Bibliography())
    x, w = stored[856], 213
    assert (x["array"], x["group"], x["file"]) == ("bordered", [w], "matrices/skew/skew-856.txt.xz")
    assert x["multiplier"] == {"generator": [76], "order": 5} and "tie" not in x and x["date"] == "2026-11-26"
    (since,) = (s for s in data["types"]["skew-hadamard"]["since"] if s["orders"] == [856])
    assert (since["status"], since["date"], since["sources"]) == ("found", x["date"], x["sources"])
    t = data["types"]["skew-hadamard"]
    assert 856 in t["listed_open"] and 856 not in t["open"] and {428, 404} <= set(t["open"]) and len(t["open"]) == 23
    text = lzma.decompress((ROOT / x["file"]).read_bytes()).decode()
    assert hashlib.sha256(text.encode()).hexdigest() == x["sha256"] and x["sha256"].startswith("7df2ed73370fb7338855")
    assert skew.found_text(x) == text == skew.stored_text(x) and skew.check_skew_text(text) == 856
    # The rows: the first of skew type, every sum 1, each unchanged by 76, of order 5 modulo 213 = 3 x 71.
    rows = x["rows"]
    values = np.array([[1 if c == "+" else -1 for c in line] for line in rows], dtype=np.int8)
    assert w == 3 * 71 and pow(76, 5, w) == 1 and all(pow(76, k, w) != 1 for k in range(1, 5))
    assert sorted({pow(76, k, w) for k in range(5)}) == [1, 25, 76, 196, 199]
    assert all(line[76 * z % w] == line[z] for line in rows for z in range(w))
    assert rows[0][0] == "+" and all(rows[0][w - z] != rows[0][z] for z in range(1, w))
    assert not any(all(line[w - z] != line[z] for z in range(1, w)) for line in rows[1:])
    assert values.sum(axis=1).tolist() == [1, 1, 1, 1] == x["row_sums"]
    assert set(autocorrelation_sum(rows, range(1, w), w)) == {-4}
    orbits = skew.multiplier_orbits([w], [76])
    assert len(orbits) - 1 == 44 and sorted(map(len, orbits)) == [1, 1, 1, *[5] * 42]
    # The same matrix a second way: the subsets where a row is -1, their circulant and back-circulant
    # (1, -1)-matrices, and the two printed arrays transcribed above.
    subsets = [set(np.flatnonzero(row == -1).tolist()) for row in values]
    assert all(len(subset) == (w - 1) // 2 == 106 for subset in subsets)
    r = np.arange(w)
    difference, total = (r[None, :] - r[:, None]) % w, (r[None, :] + r[:, None]) % w

    def incidence(subset, index):
        member = np.full(w, -1, dtype=np.int8)
        member[sorted(subset)] = 1
        return member[index]

    m1, m2, m4 = (incidence(subsets[k], difference) for k in (0, 1, 3))
    m3 = incidence(subsets[2], total)
    gram = sum(m.astype(int) @ m.astype(int).T for m in (m1, m2, incidence(subsets[2], difference), m4))
    assert np.array_equal(gram, 4 * (w + 1) * np.eye(w, dtype=int) - 4) and w - 3 == 210
    e = np.ones((1, w), dtype=np.int8)
    printed = block_matrix(WALLIS_WHITEMAN, {"e": e, "A": m1, "B": m2, "C": m3, "D": m4})
    stated = block_matrix(MOMIHARA_XIANG, {"e": e, "M1": m1, "M2": m2, "M3": m3, "M4": m4})
    assert np.array_equal(stated, -printed) and as_text(stated) == text.encode()
    h = stated.astype(int)
    assert np.array_equal(h @ h.T, 856 * np.eye(856, dtype=int)) and np.array_equal(h + h.T, 2 * np.eye(856, dtype=int))
    # The arithmetic of the note.
    assert (855, 427, 213, 856, 428, 1712) == (3**2 * 5 * 19, 7 * 61, 3 * 71, 2**3 * 107, 4 * 107, 2 * 856)
    assert math.gcd(3, 71) == 1 and all(107 % p for p in range(2, 11))
    # The grid cell of n = 214 and the page.
    info = states[856]["skew-hadamard"]
    assert info["state"] == "verified" and info["listed_open"] and orders.found(info)
    cell = orders.grid_cells(214, states).split("<td")[2]
    assert 'data-state="verified"' in cell and 'href="orders/skew-856.html"' in cell
    assert '<span class="participant" title="New result"></span>' in cell
    assert "new result of this board" in cell and "this one dates from 2026-11-26" in cell
    assert states[428]["skew-hadamard"]["state"] == "open"
    _, keys = blocks[856]
    assert {"wallis1972some", "momihara2019constructions", "sage2026unknown", "cati2024database"} <= keys
    assert {"seberry1992hadamard", "djokovic2025census", "kishan2026skew", "kline2026skew", "kumar2026skew"} <= keys
    seen = visible((pages / "orders/skew-856.html").read_text())
    assert "Construction: Wallis–Whiteman bordered array, group of order 213, Z_213" in seen
    assert "four rows on a group of order 213 placed in a bordered array, not a Goethals–Seidel quadruple." in seen
    assert "above the board's range" not in seen and "a skew circulant block needs odd n" in seen
    assert "G is the group of the integers modulo 213 under addition" in seen
    assert "Since 213 = 3 × 71, G is also the product Z 3 × Z 71 ." in seen
    assert "The matrix H of order 856 = 4(213 + 1) is the block matrix" in seen
    assert "each subset have 106 elements" in seen and "in 210 ways" in seen
    assert "the map z ↦ 76z of G, which has order 5. It has 44 orbits besides {0}." in seen
    assert "all 4,194,304 rows of skew type" in seen and "16,777,216 rows of sum 1" in seen
    assert "2,865 choices of the six values in 21,127 seconds on twelve threads" in seen
    assert "a sample and not a census" in seen and "by the account of the run" in seen
    assert "compares it with the stored file" in seen and "The repository holds the four rows" not in seen
    assert "which gives t = 10 for m = 107, while 856 = 2³ × 107" in seen and "which names 856" in seen
    assert "855 = 3² × 5 × 19, 427 = 7 × 61 and 213 = 3 × 71 are not prime powers" in seen
    assert "order 428 stays open on this board" in seen
    assert "The result has not been reviewed." in seen and "does not claim priority" in seen
    assert "is not a proof that no published construction applies" in seen
    assert 'href="../matrices/skew-856.txt" download' in (pages / "orders/skew-856.html").read_text()
    assert all(line in (pages / "orders/skew-856.html").read_text() for line in rows)
    assert not re.search(SLUGS, seen) and "—" not in seen and "[@" not in seen and "to our knowledge" not in seen
    assert "first skew" not in seen.lower() and "smallest" not in seen.lower()
    other = visible((pages / "orders/skew-1712.html").read_text())
    assert "Order 1712 is also twice 856: doubling the matrix of order 856" in other
    # A record that disagrees with the file is refused.
    for change, message in (
        ({"rows": [rows[0], rows[2], rows[1], rows[3]]}, "not the array of the rows"),
        ({"sha256": "0" * 64}, "sha256"),
        ({"multiplier": {"generator": [2], "order": 5}}, "does not have order 5"),
        ({"rows": [*rows[:3], rows[1]]}, "do not add to -4"),
    ):
        with pytest.raises(ValueError, match=message):
            skew.stored_text(x | change, check=False)


def test_order_1192_is_a_bordered_array_of_four_rows(blocks):
    """The stored matrix is the array of clark2026skew of four rows, which also fit the array of wallis1972some.

    The rows are read off the first band of the matrix: A is the type 1 matrix of the first row, and R, which
    follows the other three blocks there, is the matrix of z -> -z.
    """
    import itertools

    import numpy as np

    import skew

    x = next(m for m in orders.load_matrices()["matrices"] if m["order"] == 1192)
    assert (x["origin"], x["software"], x["parameters"]["group_order"]) == ("repository", "clark2026skew", 297)
    h = np.array([[1 if c == "+" else -1 for c in line] for line in skew.stored_text(x).split()])
    moduli, w = [3, 3, 3, 11], 297
    z = np.array(list(itertools.product(*map(range, moduli))))
    weights = [99, 33, 11, 1]
    difference, total = ((z[None] - z[:, None]) % moduli) @ weights, ((z[None] + z[:, None]) % moduli) @ weights
    r = (total == 0).astype(int)
    first, *others = h[4, 4:].reshape(4, w)
    rows = np.array([first, *(row @ r for row in others)])
    a, b, c, d = (row[difference] for row in rows)
    names = {"e": np.ones((1, w), dtype=int), "A": a, "BR": b @ r, "CR": c @ r, "DR": d @ r}
    # Each of these is symmetric: r carries a type 1 matrix to its transpose.
    names |= {"BtR": b.T @ r, "CtR": c.T @ r, "DtR": d.T @ r}
    assert np.array_equal(block_matrix(CLARK, names), h)
    # What both arrays ask of the rows: sums 1, a first row of skew type, and autocorrelations that add to -4.
    assert rows.sum(axis=1).tolist() == [1, 1, 1, 1] and np.array_equal(a + a.T, 2 * np.eye(w, dtype=int))
    assert np.array_equal(sum(m @ m.T for m in (a, b, c, d)), 4 * (w + 1) * np.eye(w, dtype=int) - 4)
    text = skew.bordered_text(["".join("+" if v == 1 else "-" for v in row) for row in rows], moduli)
    assert skew.check_skew_text(text) == 1192
    block, keys = blocks[1192]
    assert {"clark2026skew", "goethals1970skew", "wallis1972some"} <= keys
    assert "Bordered Goethals–Seidel array, group of order 297, Z_3 x Z_3 x Z_3 x Z_11" in block
    assert "The source is a software repository, not peer reviewed." in block and "dates from 2026-12-22" in block


def test_found_matrix_that_disagrees_with_its_record_is_rejected(data):
    import skew

    x = found_record(data)
    rows = x["rows"]
    for change, message in (
        ({"rows": [rows[0], rows[2], rows[1], *rows[3:]]}, "not the array of the rows"),
        ({"block_signs": [1] * 8}, "not the array of the rows"),
        ({"block_signs": [-1] * 8}, "block signs"),
        ({"rows": [rows[1], *rows[1:]]}, "skew type"),
        ({"rows": [*rows[:7], rows[0]]}, "not symmetric"),
        ({"rows": rows[:7]}, "eight rows"),
        ({"multiplier": {"generator": 2, "order": 5}}, "order 5 modulo 101"),
        ({"multiplier": {"generator": 10, "order": 4}}, "not fixed by the multiplier"),
        ({"row_sums": [1, 1, 1, 21, 19, 1, 1, 1]}, "row sums"),
        ({"rows": [*rows[:7], rows[1]]}, "do not add to zero"),
    ):
        with pytest.raises(ValueError, match=message):
            skew.stored_text(x | change, check=False)


# The bordered array as wallis1972some prints it, for the (1, -1)-matrices A, B, D (type 1) and C (type 2)
# of four subsets of the group, with e the row of ones; its diagonal is -1.
WALLIS_WHITEMAN = """
-1  +1  +1  +1    e    e    e    e
-1  -1  -1  +1   -e    e   -e    e
-1  +1  -1  -1   -e    e    e   -e
-1  -1  +1  -1   -e   -e    e    e
-eT  eT  eT  eT   A    B    C    D
-eT -eT -eT  eT  -BT   AT  -D    C
-eT  eT -eT -eT  -C    DT   A   -BT
-eT -eT  eT -eT  -DT  -C    B    AT
"""
# The same array as momihara2019constructions states it, with M1, M2, M4 of type 1 and M3 of type 2.
MOMIHARA_XIANG = """
 1  -1  -1  -1   -e   -e   -e   -e
 1   1   1  -1    e   -e    e   -e
 1  -1   1   1    e   -e   -e    e
 1   1  -1   1    e    e   -e   -e
 eT -eT -eT -eT  -M1  -M2  -M3  -M4
 eT  eT  eT -eT   M2T -M1T  M4  -M3
 eT -eT  eT  eT   M3  -M4T -M1   M2T
 eT  eT -eT  eT   M4T  M3  -M2  -M1T
"""
# The bordered array as clark2026skew states it: A is of type 1, and each other block is a type 1 matrix or its
# transpose, marked t, times the matrix R of z -> -z.
CLARK = """
 1   1   1   1   -e   -e   -e   -e
-1   1   1  -1   -e    e    e   -e
-1  -1   1   1   -e   -e    e    e
-1   1  -1   1   -e    e   -e    e
 eT  eT  eT  eT   A    BR   CR   DR
 eT -eT  eT -eT  -BR   A   -DtR  CtR
 eT -eT -eT  eT  -CR   DtR  A   -BtR
 eT  eT -eT -eT  -DR  -CtR  BtR  A
"""
# Orders above the range of the board, with the group, the multiplier, its order and its orbits outside 0.
BORDERED = {
    1416: ([353], [231], 11, 32),
    1712: ([7, 61], [4, 12], 15, 30),
    2360: ([19, 31], [16, 20], 45, 16),
    2696: ([673], [600], 21, 32),
    7496: ([1873], [491], 39, 48),
    8072: ([2017], [1851], 63, 32),
    8328: ([2081], [478], 65, 32),
    9672: ([2417], [1131], 151, 16),
    10376: ([2593], [483], 81, 32),
    10440: ([2609], [2525], 163, 16),
    12360: ([3089], [1677], 193, 16),
    5336: ([31, 43], [18, 17], 105, 16),
}
# The orders found on 2026-12-28 by joins of complete lists over the 32 classes of 32nd powers in the field of
# w = n/4 - 1 elements, each stopped at its first solution: w, the odd part n/8, the least t that the table of
# djokovic2026skew gives for it, the factors of n - 1 and of n/2 - 1, the orders that would give n as a double or as
# a product mn/2, and the lengths of the quadruples that Kline's construction would need.
POWER_CLASSES = {
    8072: (2017, 1009, 23, (7, 1153), (3, 5, 269), (4036,), (1009,)),
    8328: (2081, 1041, 5, (11, 757), (23, 181), (1388, 4164), (347, 1041)),
}
SEARCHED = dict.fromkeys(POWER_CLASSES, "2026-12-28")
# Orders found with the tie of order 7496: the prime w = n/4 - 1, the multiplier, the map of the tie,
# the factors of n - 1 and of n/2 - 1, and how many rows of sum 1 the search went through.
TIED = {
    14792: (3697, 27, 1430, (7, 2113), (3, 5, 17, 29), "83,646,370,560"),
    16712: (4177, 2, 479, (17, 983), (3, 5, 557), "20,437,026,510"),
    17096: (4273, 22, 685, (5, 13, 263), (3, 7, 11, 37), "136,804,567,065"),
    18248: (4561, 25, 2589, (71, 257), (3, 3041), "49,559,549,805"),
    18632: (4657, 16, 1100, (31, 601), (3, 3, 3, 3, 5, 23), "2,090,801,775"),
    20936: (5233, 49, 4107, (5, 53, 79), (3, 3, 1163), "121,734,443,700"),
    22088: (5521, 34, 4654, (13, 1699), (3, 3, 3, 409), "30,503,715,615"),
    15176: (3793, 13, 2916, (5, 5, 607), (3, 3, 3, 281), "60,364,537,875"),
    25928: (6481, 64, 732, (11, 2357), (3, 29, 149), "19,878,760,275"),
    28232: (7057, 223, 4054, (7, 37, 109), (3, 5, 941), "511,443,941,760"),
}
# Each joins the orders of the bordered array, with 48 orbits of a multiplier of order (w - 1)/48, so that
# the tests of that array, the slow ones among them, cover it. A further order of this kind is one line above.
BORDERED |= {order: ([w], [g], (w - 1) // 48, 48) for order, (w, g, *_) in TIED.items()}
# The found matrices from Kline's construction: order -> (t, q, the sha256 of the matrix file of that order in
# the deposit demessieres2026skew, as its README lists it). The rows of length t up to 300 are board entries.
QUATERNARY = {
    3880: (97, 19, "7ebe8c5b272ca69eb6593d89bbdb72bcf9f0d14d6b2893355a141bdf8609ea0c"),
    7416: (309, 11, "9cfee2c8503f96a82eacc467f8bbb85fdbf2654d3c394ce5b6907cc1f9dc0078"),
    8536: (97, 43, "111d541d5224c5cb915878c5d4f2685044fa2cf63169b416bff97bd03834c9e6"),
    9640: (241, 19, "5b61907e2d8c2a2bbcd75e1a04ac2e79a8732ecc8f3cb3f0ea0aee46e809ed9d"),
    9944: (113, 43, "86a000e96ef883c96de347d3ee41e2c2c07db97d332be4f075c4e83b95443aa9"),
    13192: (97, 67, "9a8e6ff83e1a02f8752a8709c747ec16eb2f1b27c8fa6b76799b02083c743f8c"),
    14344: (163, 43, "19f3ec9f1185d01dd3032e9646556e30a19b184d6ba2da23df76fb359665624c"),
    15368: (113, 67, "cb11a85a6a41250a622ace8a5ec4ab88c84a8c8ec0f791f6de7558ba86db3904"),
    23504: (113, 103, "1b4951d734e89583454e4c528e7cfc7d450b77705d7bdcd0106ee0fb1f2b65bd"),
    29488: (97, 151, "a887a301d04bcf022c3df3aaaa0a9da850c7d67df6f4e01add9175ce2190c331"),
    38800: (97, 199, "a44a937c9bd87bafa6f7af32b3a262c63bac5dc5a3f80b4be36d28870fa2e780"),
}
# The bordered matrix whose rows are unions of classes of a field, with the sha256 that its report gives for its
# own file: the same four rows in the array KLINE_BORDERED.
CLASSES = {9608: "465c1bd842dec663d1a2cb169a49e0c0778f55cb4ae1e33bfca516ebc2e54b24"}
# The bordered array as kline2026order states it: A is the type 1 matrix of the first row, Di that of row i with
# its columns in the order of -z, and Ti that of row i with its rows in that order.
KLINE_BORDERED = """
  1   1   1   1  -e  -e  -e  -e
 -1   1  -1   1  -e  -e   e   e
 -1   1   1  -1  -e   e   e  -e
 -1  -1   1   1  -e   e  -e   e
 eT  eT  eT  eT   A   D2  D3  D4
 eT  eT -eT -eT  -D2  A  -T4  T3
 eT -eT -eT  eT  -D3  T4  A  -T2
 eT -eT  eT -eT  -D4 -T3  T2  A
"""
QUATERNARY_ENTRIES = {
    97: "n97-3341951b2d96c540e00a",
    113: "n113-21902e3249030b90106f",
    163: "n163-b7c6f907a4b69d7e830b",
    241: "n241-9714194edb843dee6dee",
}


def block_matrix(pattern, names):
    """The numpy block matrix of a pattern of signed names: a leading - negates, a trailing T transposes."""
    import numpy as np

    def block(word):
        sign = -1 if word[0] == "-" else 1
        word = word.lstrip("+-")
        if word == "1":
            return np.full((1, 1), sign, dtype=np.int8)
        m = names[word.removesuffix("T")]
        return sign * (m.T if word.endswith("T") else m)

    return np.block([[block(word) for word in line.split()] for line in pattern.strip().splitlines()])


def text_sha256(h):
    """The sha256 of the matrix file of a numpy matrix of 1 and -1, built in place to spare memory."""
    import hashlib

    import numpy as np

    digest = hashlib.sha256()
    for i in range(0, len(h), 1024):
        part = h[i : i + 1024]
        out = np.full((len(part), len(h) + 1), ord("-"), dtype=np.uint8)
        out[:, -1] = ord("\n")
        out[:, :-1][part > 0] = ord("+")
        digest.update(out)
    return digest.hexdigest()


def check_products(h, step=1024):
    """Assert H H^T = nI and H + H^T = 2I for an int8 matrix H of order n, in blocks of rows.

    Entries are 1 and -1 and n is below 2^24, so the float32 products are exact integers. Only one
    block of rows and one of columns are held as float32 at a time, and nothing else of order n is made.
    """
    import numpy as np

    n = len(h)
    assert h.shape == (n, n) and h.dtype == np.int8 and n < 2**24
    for i in range(0, n, step):
        rows = h[i : i + step]
        assert np.array_equal(rows * rows, np.ones_like(rows)), i
        twice = rows.astype(np.int16) + h[:, i : i + step].T
        expected = np.zeros_like(twice)
        expected[np.arange(len(rows)), np.arange(i, i + len(rows))] = 2
        assert np.array_equal(twice, expected), i
        left = rows.astype(np.float32)
        for j in range(i, n, step):
            product = left @ h[j : j + step].T.astype(np.float32)
            expected = np.zeros_like(product)
            if i == j:
                np.fill_diagonal(expected, n)
            assert np.array_equal(product, expected), (i, j)


def as_text(h):
    """A numpy matrix of 1 and -1 as the bytes of a matrix file."""
    import numpy as np

    out = np.full((len(h), len(h) + 1), ord("\n"), dtype=np.uint8)
    out[:, :-1] = np.where(h > 0, ord("+"), ord("-"))
    return out.tobytes()


def bordered_records(data):
    found = {order: x for order, x in above_records(data).items() if x["array"] == "bordered" and "classes" not in x}
    assert sorted(found) == sorted(BORDERED)
    return found


def class_records(data):
    found = {order: x for order, x in above_records(data).items() if "classes" in x}
    assert sorted(found) == sorted(CLASSES) and all(x["array"] == "bordered" for x in found.values())
    return found


def above_records(data):
    """The found matrices of orders above the range of the board, which have no stored file."""
    stored = orders.validate_matrices(orders.load_matrices(), data, Bibliography())
    found = {order: x for order, x in stored.items() if orders.beyond_range(data, order) and x["origin"] == "found"}
    assert sorted(found) == sorted([*BORDERED, *CLASSES, 3352, 5392, *QUATERNARY])
    assert found[5392]["array"] == "bordered8"
    return found


@pytest.mark.parametrize(
    "order", [pytest.param(o, marks=[pytest.mark.slow] if o > 8000 else []) for o in sorted(BORDERED)]
)
def test_bordered_matrix_is_the_array_of_the_sources(data, order):
    """A found matrix above the range is the bordered array of four subsets of a cyclic group, as both sources give it.

    The build places the rows on Z_m1 x Z_m2 with pairs in lexicographic order. Here the group is taken as
    the integers modulo w, the blocks are the circulant and back-circulant (1, -1)-matrices of the four
    subsets where a row is -1, and the two printed arrays are transcribed above.
    """
    import hashlib
    import math

    import numpy as np

    import skew

    x = bordered_records(data)[order]
    moduli, generator, size, orbits = BORDERED[order]
    assert (x["group"], x["multiplier"]) == (moduli, {"generator": generator, "order": size})
    assert "file" not in x and x["origin"] == "found"
    assert x["date"] == SEARCHED.get(order, "2026-11-26" if order > 14000 else "2026-11-25")
    assert order not in orders.in_range(data) and not (ROOT / f"matrices/skew/skew-{order}.txt.xz").exists()
    w = math.prod(moduli)
    assert order == 4 * (w + 1) and x["parameters"]["group_order"] == w
    text = skew.stored_text(x, check=False)
    assert hashlib.sha256(text.encode()).hexdigest() == x["sha256"] and text.count("\n") == order
    if not skew.rebuilt_in_build(order):
        # The build checks the rows only at this order; this is its exact check of the matrix.
        assert skew.check_skew_text(text) == order
    # From here on the text is needed only through its sha256, and the largest is 438 MB.
    del text
    # The moduli are coprime, so r -> (r mod m1, r mod m2) is a bijection from the integers modulo w,
    # and place[r] is the position of the image of r in the record's order.
    place = np.zeros(w, dtype=int)
    for m in moduli:
        place = place * m + np.arange(w) % m
    assert sorted(place.tolist()) == list(range(w))
    rows = np.array([[1 if c == "+" else -1 for c in line] for line in x["rows"]], dtype=np.int8)
    cyclic = rows[:, place]
    # The subsets of the sources: where a row is -1. Each has (w - 1) / 2 elements, and the first holds
    # exactly one of z and -z for every nonzero z.
    subsets = [set(np.flatnonzero(row == -1).tolist()) for row in cyclic]
    assert all(len(subset) == (w - 1) // 2 for subset in subsets)
    assert 0 not in subsets[0] and all((z in subsets[0]) != ((w - z) in subsets[0]) for z in range(1, w))
    r = np.arange(w)
    difference, total = (r[None, :] - r[:, None]) % w, (r[None, :] + r[:, None]) % w
    back = np.empty(w, dtype=int)
    back[place] = r

    def incidence(subset, index):
        """The (1, -1)-matrix with 1 where the index lies in the subset, in the record's order of the group."""
        member = np.full(w, -1, dtype=np.int8)
        member[sorted(subset)] = 1
        return member[index][np.ix_(back, back)]

    m1, m2, m4 = (incidence(subsets[k], difference) for k in (0, 1, 3))
    m3 = incidence(subsets[2], total)
    # The hypothesis of both sources on the four subsets, as the first states it for their type 1 matrices.
    gram = sum(m.astype(np.float32) @ m.astype(np.float32).T for m in (m1, m2, incidence(subsets[2], difference), m4))
    assert np.array_equal(gram, 4 * (w + 1) * np.eye(w, dtype=np.float32) - 4)
    del gram
    e = np.ones((1, w), dtype=np.int8)
    stated = block_matrix(MOMIHARA_XIANG, {"e": e, "M1": m1, "M2": m2, "M3": m3, "M4": m4})
    assert stated.shape == (order, order) and stated.dtype == np.int8
    if order < 6000:
        printed = block_matrix(WALLIS_WHITEMAN, {"e": e, "A": m1, "B": m2, "C": m3, "D": m4})
        assert np.array_equal(stated, -printed)
        del printed
    assert text_sha256(stated) == x["sha256"]
    check_products(stated)
    # What the record says of the rows.
    assert x["row_sums"] == [1, 1, 1, 1] == rows.sum(axis=1).tolist()
    found = skew.multiplier_orbits(moduli, generator)
    assert len(found) == orbits + 1 and found[0] == [0] and math.lcm(*map(len, found)) == size
    assert all(len({line[i] for i in orbit}) == 1 for line in x["rows"] for orbit in found)


def test_bordered_array_over_a_group_that_is_not_cyclic():
    """Four rows on Z_3 x Z_3 give a skew-Hadamard matrix of order 40; the blocks follow the definition."""
    import itertools

    import numpy as np

    import skew

    moduli, rows = [3, 3], ["++-+++---", "--+-++-++", "--+-++++-", "--++-+++-"]
    text = skew.bordered_text(rows, moduli)
    assert skew.check_skew_text(text) == 40
    elements = list(itertools.product(range(3), range(3)))
    assert skew.group_elements(moduli) == elements and elements[:4] == [(0, 0), (0, 1), (0, 2), (1, 0)]
    values = [dict(zip(elements, (1 if c == "+" else -1 for c in row), strict=True)) for row in rows]
    one = lambda f: np.array([[f[(c - a) % 3, (d - b) % 3] for c, d in elements] for a, b in elements])  # noqa: E731
    two = lambda f: np.array([[f[(c + a) % 3, (d + b) % 3] for c, d in elements] for a, b in elements])  # noqa: E731
    a, b, c, d = one(values[0]), one(values[1]), two(values[2]), one(values[3])
    assert skew.type_one(rows[0], moduli) == skew.matrix_text(a.tolist()).split()
    assert skew.type_two(rows[2], moduli) == skew.matrix_text(c.tolist()).split()
    # The type 1 matrix is not circulant here, and no order of the elements makes it so: none has order 9.
    assert a.tolist() != [[a[0][(j - i) % 9] for j in range(9)] for i in range(9)]
    names = {"e": np.ones((1, 9), dtype=int), "M1": -a, "M2": -b, "M3": -c, "M4": -d}
    assert as_text(block_matrix(MOMIHARA_XIANG, names)) == text.encode()
    # Over a cyclic group the two types are the circulant and the back-circulant matrix of the row.
    row = "++-+---"
    assert skew.type_one(row, [7]) == ["".join(row[(j - i) % 7] for j in range(7)) for i in range(7)]
    assert skew.type_two(row, [7]) == ["".join(row[(j + i) % 7] for j in range(7)) for i in range(7)]
    with pytest.raises(ValueError, match="four rows"):
        skew.bordered_text(rows[:3], moduli)
    with pytest.raises(ValueError, match="four rows"):
        skew.bordered_text(rows, [3, 5])


def test_rows_of_order_9608_are_those_of_the_report_and_of_kline(data):
    """The rows from the formula of the report, and from the rows and the step of the two releases of Kline.

    The field of 7^4 elements is built from the matrix of multiplication by x, with x^4 = 2 + x^2 + x^3 as in the
    report, and a row is held by the exponents of x.
    """
    import itertools

    import numpy as np

    import skew

    x = class_records(data)[9608]
    assert (x["group"], x["row_sums"]) == ([7, 7, 7, 7], [1, 1, 1, 1]) and 4 * (7**4 + 1) == 9608 == 2**3 * 1201
    times_x = np.array([[0, 0, 0, 2], [1, 0, 0, 0], [0, 1, 0, 1], [0, 0, 1, 1]])
    powers = [(1, 0, 0, 0)]
    for _ in range(2399):
        powers.append(tuple((times_x @ powers[-1] % 7).tolist()))
    assert len(set(powers)) == 2400 and tuple((times_x @ powers[-1] % 7).tolist()) == powers[0]
    exponent = {z: e for e, z in enumerate(powers)}
    # The report: with y = x^50, a generator of the field of 49 elements, h_s is 1 at y^j when (j + s) mod 16 < 8,
    # and the row of s has the value h_s(y^floor(e/2)) at x^e.
    e = np.arange(2400)
    reported = [np.where((e // 2 % 48 + s) % 16 < 8, 1, -1) for s in (0, 2, 4, 6)]
    elements = list(itertools.product(range(7), repeat=4))
    lines = ["".join("+" if not any(z) or row[exponent[z]] == 1 else "-" for z in elements) for row in reported]
    assert lines == x["rows"] == skew.class_rows(x) and skew.bordered_rows(x) == lines
    # What the array asks, with the group as a 7 x 7 x 7 x 7 grid and every shift taken.
    grids = [np.array([1 if c == "+" else -1 for c in line]).reshape(7, 7, 7, 7) for line in lines]
    axes = (0, 1, 2, 3)
    for grid in grids:
        read_backwards = np.roll(grid[::-1, ::-1, ::-1, ::-1], 1, axes)
        assert grid.sum() == 1 == grid[0, 0, 0, 0] and np.array_equal(
            grid + read_backwards, 2 * (np.indices((7,) * 4).sum(0) == 0)
        )
    sums = {z: sum(int((g * np.roll(g, z, axes)).sum()) for g in grids) for z in elements}
    assert sums.pop((0, 0, 0, 0)) == 4 * 2401 and set(sums.values()) == {-4}
    # kline2026order at p = 7: i^2 = -1, z = 1 + 2i, g(m z^j) = eta(m) h_j for m modulo 7 with eta the quadratic
    # character, and row k is y -> g(z^(2k) y). The step of kline2026skew puts h(t^50) at t^2 and at x t^2.
    i = powers[600]
    assert powers[1200] == (6, 0, 0, 0)
    z = exponent[tuple((a + 2 * b) % 7 for a, b in zip((1, 0, 0, 0), i, strict=True))]
    g = {}
    for j, h in enumerate((1, 1, -1, -1, 1, -1, -1, 1)):
        g |= {(j * z + exponent[m, 0, 0, 0]) % 2400: h if m in (1, 2, 4) else -h for m in range(1, 7)}
    assert sorted(g) == list(range(0, 2400, 50))
    kline = [np.array([g[(50 * (a // 2) + 2 * k * z) % 2400] for a in range(2400)]) for k in range(4)]
    # With the change of variable z -> x^2 z each of his rows is one of the report's rows or its negative.
    carried = [np.roll(row, -2) for row in kline]
    assert [[(n, s) for n in range(4) for s in (1, -1) if np.array_equal(row, s * reported[n])] for row in carried] == [
        [(0, -1)],
        [(3, -1)],
        [(2, 1)],
        [(1, -1)],
    ]


def test_classes_that_do_not_describe_the_rows_are_rejected(data):
    import skew

    x = class_records(data)[9608]
    for change, message in (
        ({"shifts": [0, 4, 8, 13]}, "not the ones its classes describe"),
        ({"shifts": [4, 0, 8, 12]}, "not the ones its classes describe"),
        ({"number": 96}, "not the ones its classes describe"),
        ({"shifts": [0, 4, 8]}, "four shifts"),
        ({"number": 75}, "not an even divisor of 2400"),
        ({"number": 64}, "not an even divisor of 2400"),
        ({"modulus": [1, 0, 0, 0, 1]}, "not the nonzero polynomials"),
        ({"modulus": [0, 0, 0, 0, 1]}, "not the nonzero polynomials"),
        ({"modulus": [5, 0, 6, 6, 2]}, "not that of the polynomials"),
        ({"modulus": [5, 0, 6, 1]}, "not that of the polynomials"),
        ({"modulus": [-2, 0, 6, 6, 1]}, "not that of the polynomials"),
    ):
        with pytest.raises(ValueError, match=message):
            skew.bordered_rows(x | {"classes": x["classes"] | change})
    with pytest.raises(ValueError, match="not that of the polynomials"):
        skew.class_rows(x | {"group": [7, 7, 49]})
    # In a field of p elements x is a constant: 3 generates the nonzero integers modulo 7, and 0 none of them.
    small = {"order": 32, "group": [7], "classes": {"modulus": [4, 1], "number": 2, "shifts": [0, 1, 0, 1]}}
    assert skew.class_rows(small) == ["+++-+--", "+--+-++", "+++-+--", "+--+-++"]
    with pytest.raises(ValueError, match="not the nonzero polynomials"):
        skew.class_rows(small | {"group": [3], "classes": small["classes"] | {"modulus": [0, 1]}})


@pytest.mark.slow
@pytest.mark.parametrize("order", sorted(CLASSES))
def test_matrix_from_classes_is_the_array_of_the_sources(data, order):
    """The build checks only the rows at this order; this rebuilds the matrix and checks it exactly.

    The matrix of the record is the array of momihara2019constructions and that of the report the array of
    kline2026order, for the same four rows. Both are built here from the elements of the group.
    """
    import itertools

    import numpy as np

    import skew

    x = class_records(data)[order]
    text = skew.stored_text(x, check=False)
    assert skew.check_skew_text(text) == order
    del text
    p, k = x["group"][0], len(x["group"])
    z = np.array(list(itertools.product(range(p), repeat=k)))
    weights = p ** np.arange(k)[::-1]
    rows = [np.array([1 if c == "+" else -1 for c in line], dtype=np.int8) for line in x["rows"]]
    difference, total = ((z[None] + sign * z[:, None]) % p @ weights for sign in (-1, 1))
    opposite = (-z[None] - z[:, None]) % p @ weights
    e = np.ones((1, len(z)), dtype=np.int8)
    blocks = {f"M{i + 1}": -rows[i][total if i == 2 else difference] for i in range(4)}
    stated = block_matrix(MOMIHARA_XIANG, {"e": e} | blocks)
    assert stated.dtype == np.int8 and text_sha256(stated) == x["sha256"]
    check_products(stated)
    del stated, blocks
    blocks = {f"D{i + 1}": rows[i][opposite] for i in (1, 2, 3)} | {f"T{i + 1}": rows[i][total] for i in (1, 2, 3)}
    reported = block_matrix(KLINE_BORDERED, {"e": e, "A": rows[0][difference]} | blocks)
    assert text_sha256(reported) == CLASSES[order] and CLASSES[order] in x["checked"]
    check_products(reported)


def test_bordered_record_that_disagrees_with_its_rows_is_rejected(data):
    import skew

    x = bordered_records(data)[1712]
    rows = x["rows"]
    for change, message in (
        ({"rows": [rows[0], rows[2], rows[1], rows[3]]}, "does not match its sha256"),
        ({"sha256": "0" * 64}, "does not match its sha256"),
        ({"rows": [rows[1], *rows[1:]]}, "skew type"),
        ({"rows": rows[:3]}, "four rows"),
        ({"rows": [rows[0], rows[1], rows[2], rows[3].translate(str.maketrans("+-", "-+"))]}, "row sums"),
        ({"row_sums": [1, 1, 1, 3]}, "row sums"),
        ({"rows": [*rows[:3], rows[1]]}, "do not add to -4"),
        ({"multiplier": {"generator": [4, 12], "order": 5}}, "does not have order 5"),
        ({"multiplier": {"generator": [4, 13], "order": 3}}, "not fixed by the multiplier"),
        ({"multiplier": {"generator": [7, 12], "order": 15}}, "not a unit"),
        ({"group": [3, 7, 61]}, "not a product of odd cyclic groups of order 427"),
        ({"group": [427]}, "skew type"),
        ({"parameters": {"group_order": 428}}, "group order"),
        ({"array": "other"}, "unknown array"),
    ):
        with pytest.raises(ValueError, match=message):
            skew.stored_text(x | change, check=False)
    # A record whose rows give a matrix that is not skew-Hadamard fails the exact check: here the
    # digest is the one of the rebuilt text and the rows are checked by a function that accepts them.
    import hashlib

    wrong = skew.bordered_text([rows[0], rows[1], rows[2], rows[1]], x["group"])
    bad = x | {"rows": [*rows[:3], rows[1]], "sha256": hashlib.sha256(wrong.encode()).hexdigest()}
    with pytest.MonkeyPatch.context() as patch, pytest.raises(ValueError, match="not a skew-Hadamard matrix"):
        patch.setattr(skew, "bordered_rows", lambda record: record["rows"])
        skew.stored_text(bad)


# The pattern of the bordered eight-block array, transcribed apart from site/skew.py.
EIGHT_BLOCKS = """
 X1  X2  X3  X4  X5  X6  X7  X8
-X2  X1  X4 -X3  X6 -X5 -X8  X7
-X3 -X4  X1  X2  X7  X8 -X5 -X6
-X4  X3 -X2  X1  X8 -X7  X6 -X5
-X5 -X6 -X7 -X8  X1  X2  X3  X4
-X6  X5 -X8  X7 -X2  X1 -X4  X3
-X7  X8  X5 -X6 -X3  X4  X1 -X2
-X8 -X7  X6  X5 -X4 -X3  X2  X1
"""


def eight_block_rows(w):
    """Every row of + and - of odd length w of skew type, and every symmetric one of sum 1."""
    import itertools

    half = (w - 1) // 2
    swap = {"+": "-", "-": "+"}
    of_skew_type = [
        "+" + "".join(x) + "".join(swap[c] for c in reversed(x)) for x in itertools.product("+-", repeat=half)
    ]
    symmetric = [c + "".join(x) + "".join(reversed(x)) for c in "+-" for x in itertools.product("+-", repeat=half)]
    return of_skew_type, [x for x in symmetric if x.count("+") - x.count("-") == 1]


def autocorrelations(rows):
    """The sum over the rows of their periodic autocorrelations, at each nonzero shift."""
    w = len(rows[0])
    values = [[1 if c == "+" else -1 for c in x] for x in rows]
    return [sum(v[j] * v[(j + s) % w] for v in values for j in range(w)) for s in range(1, w)]


def eight_block_matrix(rows):
    """The bordered eight-block array from the matrices T and R, Kronecker products and the pattern above."""
    import numpy as np

    w = len(rows[0])
    one = np.eye(w, dtype=np.int8)
    shift, back = np.roll(one, 1, axis=1), one[::-1]
    j, i = np.meshgrid(np.arange(w), np.arange(w))
    values = np.array([[1 if c == "+" else -1 for c in x] for x in rows], dtype=np.int8)
    # x_0 I + x_1 T + ... + x_(w-1) T^(w-1) has x[(j - i) mod w] in position (i, j): T^k has its ones at j - i = k.
    circulant = [v[(j - i) % w] for v in values]
    if w < 20:
        powers = [np.linalg.matrix_power(shift.astype(int), k) for k in range(w)]
        assert all(
            np.array_equal(c, sum(a * m for a, m in zip(v, powers, strict=True)))
            for c, v in zip(circulant, values, strict=True)
        )
    # Entries are 0, 1 and -1, so the float32 products are exact.
    times_back = [(c.astype(np.float32) @ back.astype(np.float32)).astype(np.int8) for c in circulant[1:]]
    names = {"X1": circulant[0]} | {f"X{k + 2}": m for k, m in enumerate(times_back)}
    p = block_matrix(EIGHT_BLOCKS, names)
    s = block_matrix(EIGHT_BLOCKS, {f"X{k}": np.ones((1, 1), dtype=np.int8) for k in range(1, 9)})
    e = np.ones((w, 1), dtype=np.int8)
    return np.block([[s.T, np.kron(s, e.T)], [-np.kron(s.T, e), p]]), names


def test_eight_block_pattern_has_the_properties_the_argument_uses():
    """What the page's argument for the bordered eight-block array asks of the pattern, checked exactly."""
    import numpy as np

    import skew

    words = [line.split() for line in EIGHT_BLOCKS.strip().splitlines()]
    pattern = [[int(word.lstrip("-")[1:]) * (-1 if word[0] == "-" else 1) for word in line] for line in words]
    assert pattern == [list(band) for band in skew.BORDERED8]
    sign = np.sign(np.array(pattern))
    block = np.abs(np.array(pattern))
    # S is a skew-Hadamard matrix of order 8.
    assert np.array_equal(sign @ sign.T, 8 * np.eye(8, dtype=int)) and np.array_equal(
        sign + sign.T, 2 * np.eye(8, dtype=int)
    )
    # Block 1 fills the diagonal, the same block stands in (i, j) and (j, i), and every block stands once
    # in each row and each column.
    assert np.array_equal(block, block.T) and set(np.diag(block)) == {1}
    assert all(sorted(line) == list(range(1, 9)) for line in [*block.tolist(), *block.T.tolist()])
    # For two different rows the columns fall into pairs: the same two blocks in exchanged places,
    # with opposite products of signs.
    for a in range(8):
        for b in range(a):
            where = {(block[a][m], block[b][m]): sign[a][m] * sign[b][m] for m in range(8)}
            assert len(where) == 8 and all(where[x, y] == -where[y, x] for x, y in where)


@pytest.mark.parametrize(("w", "count"), [(3, 2), (5, 4), (7, 0), (9, 30)])
def test_bordered_eight_block_array_at_small_orders(w, count):
    """Every choice of rows that meets the conditions of the array gives a skew-Hadamard matrix of order 8(w + 1).

    The rows are found by exhaustive search: one of skew type and seven symmetric of sum 1, up to the
    order of the seven, with periodic autocorrelations adding to -8.
    """
    import itertools

    import numpy as np

    import skew

    of_skew_type, symmetric = eight_block_rows(w)
    found = [
        [first, *others]
        for first in of_skew_type
        for others in itertools.combinations_with_replacement(symmetric, 7)
        if set(autocorrelations([first, *others])) == {-8}
    ]
    assert len(found) == count
    order = 8 * (w + 1)
    for rows in found:
        text = skew.bordered8_text(rows)
        assert skew.check_skew_text(text) == order
        h, names = eight_block_matrix(rows)
        assert as_text(h) == text.encode()
        h = h.astype(int)
        assert np.array_equal(h @ h.T, order * np.eye(order, dtype=int))
        assert np.array_equal(h + h.T, 2 * np.eye(order, dtype=int))
        # The steps of the page's argument: the blocks are amicable, their Gram matrices add to
        # 8(w + 1)I - 8J, and every row sum is 1.
        blocks = [names[f"X{k}"].astype(int) for k in range(1, 9)]
        assert all(np.array_equal(x @ y.T, y @ x.T) for x in blocks for y in blocks)
        assert np.array_equal(sum(x @ x.T for x in blocks), order * np.eye(w, dtype=int) - 8)
        assert all((x.sum(axis=1) == 1).all() for x in blocks)
        assert np.array_equal(blocks[0] + blocks[0].T, 2 * np.eye(w, dtype=int))
        assert all(np.array_equal(x, x.T) for x in blocks[1:])
    # Rows that miss one condition do not give a skew-Hadamard matrix: the sum -8, a row sum, the skew type.
    if w == 9:
        good = found[0]
        other = next(x for x in symmetric if set(autocorrelations([*good[:7], x])) != {-8})
        minus = good[7].translate(str.maketrans("+-", "-+"))
        assert set(autocorrelations([*good[:7], minus])) == {-8}
        for rows in ([*good[:7], other], [*good[:7], minus], [good[1], *good[1:]]):
            with pytest.raises(ValueError):
                skew.check_skew_text(skew.bordered8_text(rows))


def eight_block_record(rows, **changes):
    """A record for the bordered eight-block array of rows of length 9, as the baseline file would hold it."""
    import hashlib

    import skew

    return {
        "order": 80,
        "sha256": hashlib.sha256(skew.bordered8_text(rows).encode()).hexdigest(),
        "construction": "Bordered eight-block array",
        "parameters": {"group_order": 9, "group": "Z_9"},
        "sources": ["wallis1972some", "kotsireas2008new"],
        "origin": "found",
        "array": "bordered8",
        "date": "2026-11-25",
        "contributors": [{"name": "vxvware", "github": "vxvware"}],
        "derivation": "It was derived for a test.",
        "rows": rows,
        "multiplier": {"generator": 1, "order": 1},
        "row_sums": [1] * 8,
        "search": "An exhaustive search.",
        "checked": "Nothing else was checked.",
        "generated": "a test",
    } | changes


def test_bordered_eight_block_record_is_checked_and_described(data):
    from test_site import SLUGS, visible

    import skew

    rows = ["+++++----", "+++----++", "++-+--+-+", "++--++--+", "+-++--++-", "+-++--++-", "+-++--++-", "+-+-++-+-"]
    x = eight_block_record(rows)
    text = skew.stored_text(x)
    assert text == skew.bordered8_text(rows) == skew.found_text(x) and text.count("\n") == 80
    swap = str.maketrans("+-", "-+")
    for change, message in (
        ({"rows": [rows[0], rows[2], rows[1], *rows[3:]]}, "does not match its sha256"),
        ({"sha256": "0" * 64}, "does not match its sha256"),
        ({"rows": [rows[1], *rows[1:]]}, "skew type"),
        ({"rows": [*rows[:7], rows[0]]}, "not symmetric"),
        ({"rows": rows[:7]}, "eight rows"),
        ({"rows": [*rows[:7], rows[7].translate(swap)]}, "row sums"),
        ({"row_sums": [1] * 7 + [3]}, "row sums"),
        ({"rows": [*rows[:7], rows[1]]}, "do not add to -8"),
        ({"multiplier": {"generator": 1, "order": 3}}, "does not have order 3"),
        ({"multiplier": {"generator": 2, "order": 6}}, "not fixed by the multiplier"),
        ({"multiplier": {"generator": 3, "order": 1}}, "does not have order"),
        ({"order": 84}, "8\\(w \\+ 1\\)"),
        ({"parameters": {"group_order": 11}}, "group order"),
    ):
        with pytest.raises(ValueError, match=message):
            skew.stored_text(x | change, check=False)
    # The record needs its fields in the baseline file.
    assert orders.ARRAY_FIELDS["bordered8"] == ("derivation",)
    doc = {"matrices": [*orders.load_matrices()["matrices"], x | {"order": 2000}]}
    assert 2000 in orders.validate_matrices(doc, data, Bibliography())
    doc["matrices"][-1] = {k: v for k, v in x.items() if k != "derivation"} | {"order": 2000}
    with pytest.raises(ValueError, match="lacks a field of a found matrix"):
        orders.validate_matrices(doc, data, Bibliography())
    # The page says that the array is not from a published source and gives the argument as ours.
    page = skew.order_page(
        data | {"range": data["range"] | {"max": 76}}, 80, orders.beyond_state(), {80: x}, {}, Bibliography()
    )
    seen = visible(page)
    # The page says once, not twice, that the array was not found in the sources read.
    assert "We did not find this array in the sources we read" not in seen
    assert "We did not find an eight-block bordered skew array in the sources we read" in seen
    assert "which is not a proof that none is published" in seen and "It was derived for a test." in seen
    assert "The statement that this matrix is skew-Hadamard rests on the exact check of the build." in seen
    assert "The argument that follows is ours and has not been reviewed." in seen
    assert "X1 is the circulant matrix of the first of the eight rows" in seen
    assert "X2, …, X8 are the back-circulant matrices of the other seven" in seen
    assert "add to −8 at every nonzero shift" in seen and "these eight products add to 80I − 8J" in seen
    assert "The matrix H of order 80 = 8(9 + 1) has four parts." in seen
    assert "gives 8I + 8 × 9I = 80I for the first 8 rows" in seen
    assert "−X2  X1  X4 −X3  X6 −X5 −X8  X7\n" in page and "−1  1  1 −1  1 −1 −1  1\n" in page
    assert "  Sᵀ       S ⊗ eᵀ\n −Sᵀ ⊗ e   P" in page
    assert "the subgroup of order 1 generated by 1" in seen and "It has 8 orbits besides {0}." in seen
    assert "eight rows of length 9 placed in a bordered array, not a Goethals–Seidel quadruple" in seen
    assert all(line in page for line in rows)
    assert not re.search(SLUGS, seen) and "—" not in seen and "[@" not in seen and "to our knowledge" not in seen


def carried_by(row, t, w):
    """The row y with y(tz) = x(z) for every z modulo w."""
    out = [""] * w
    for z, c in enumerate(row):
        out[t * z % w] = c
    return "".join(out)


def autocorrelation_sum(rows, shifts, w):
    values = [[1 if c == "+" else -1 for c in row] for row in rows]
    return [sum(v[z] * v[(z + s) % w] for v in values for z in range(w)) for s in shifts]


def test_order_2696_ties_the_third_and_fourth_rows_to_the_first_two(board, data, states, tmp_path, pages):
    """The record of order 2696 names the map z -> 58z, which carries the first two rows to the other two."""
    from test_site import visible

    import skew

    records = bordered_records(data)
    x, w = records[2696], 673
    assert x["tie"] == {"multiplier": [58], "chains": [[1, 3], [2, 4]]}
    assert [o for o, r in records.items() if "tie" in r] == sorted([2696, 7496, 10376, *TIED])
    a, b, c, d = x["rows"]
    assert 58 * 58 % w == w - 1 and skew.tie_classes(x) == 8
    assert all(c[58 * z % w] == a[z] and d[58 * z % w] == b[z] for z in range(w))
    assert carried_by(a, 58, w) == c and carried_by(b, 58, w) == d
    # Carried once more, the third row is the first read backwards, and the fourth the second read backwards.
    assert carried_by(c, 58, w) == a[0] + a[:0:-1] != a and carried_by(d, 58, w) == b[0] + b[:0:-1]
    # 58 is not among the multipliers that fix the rows, nor the negative of one.
    fixing = {pow(600, k, w) for k in range(21)}
    assert len(fixing) == 21 and 58 not in fixing and w - 58 not in fixing and c != a
    # The sum of the four autocorrelations is the same at s and at 58s, from the tie alone:
    # it holds for any two rows in place of a and b.
    one, two = "+" * 300 + "-" * 373, ("+-+" * 225)[:673]
    rows = [one, two, carried_by(one, 58, w), carried_by(two, 58, w)]
    total = autocorrelation_sum(rows, range(1, 40), w)
    assert total == autocorrelation_sum(rows, [58 * s % w for s in range(1, 40)], w) and len(set(total)) > 1
    for change, message in (
        ({"tie": {"multiplier": [600], "chains": [[1, 3], [2, 4]]}}, "row 3 is not row 1 carried"),
        ({"tie": {"multiplier": [672], "chains": [[1, 3], [2, 4]]}}, "row 3 is not row 1 carried"),
        ({"tie": {"multiplier": [615], "chains": [[1, 3], [2, 4]]}}, "row 3 is not row 1 carried"),
        ({"tie": {"multiplier": [58], "chains": [[1, 3], [4, 2]]}}, "row 2 is not row 4 carried"),
        ({"tie": {"multiplier": [58], "chains": [[1, 3]]}}, "does not sort the rows"),
        ({"tie": {"multiplier": [58], "chains": [[1, 3], [2], [4]]}}, "does not sort the rows"),
        ({"tie": {"multiplier": [58], "chains": [[1, 3]], "fixed": [2, 4]}}, "row 2 is not fixed"),
        ({"tie": {"multiplier": [0], "chains": [[1, 3], [2, 4]]}}, "not a unit"),
        ({"tie": {"multiplier": [58, 1], "chains": [[1, 3], [2, 4]]}}, "not a unit"),
    ):
        with pytest.raises(ValueError, match=message):
            skew.stored_text(x | change, check=False)
    assert w - 58 == 615
    tmp_path = pages
    seen = visible((tmp_path / "orders/skew-2696.html").read_text())
    assert "The rows are tied by the map σ: z ↦ 58z of G." in seen
    assert "a row x carried by σ is the row y with y(σ(z)) = x(z) for every z in G" in seen
    assert "Then the third row is the first carried by σ and the fourth row is the second carried by σ." in seen
    assert "is the same at s and at σ(s)" in seen and "has the first and second rows to choose" in seen
    assert "there are 8 such sets" in seen
    assert (
        "all 65,536 rows of skew type and all 601,080,390 rows of sum 1" in seen and "It found 1,024 solutions" in seen
    )
    assert "the map z ↦ 600z of G, which has order 21. It has 32 orbits besides {0}." in seen
    assert "which gives t = 18 for m = 337, while 2696 = 2³ × 337" in seen
    assert "673 is a prime congruent to 33 modulo 64, which is neither 5 modulo 8 nor 9 modulo 16" in seen
    assert (w % 64, w % 8, w % 16, 2695, 1347) == (33, 1, 1, 5 * 7**2 * 11, 3 * 449)
    assert "tied by the map" not in visible((tmp_path / "orders/skew-1416.html").read_text())
    other = visible((tmp_path / "orders/skew-5392.html").read_text())
    assert "Order 5392 is also twice 2696: doubling the matrix of order 2696" in other


def test_order_7496_ties_the_third_and_fourth_rows_to_the_second(board, data, states, tmp_path, pages):
    """The record of order 7496 names the map z -> 1823z, which fixes the first row and carries the second on."""
    from test_site import visible

    import skew

    x, w, t = bordered_records(data)[7496], 1873, 1823
    assert x["tie"] == {"multiplier": [t], "chains": [[2, 3, 4]], "fixed": [1]}
    a, b, c, d = x["rows"]
    fixing = {pow(491, k, w) for k in range(39)}
    assert len(fixing) == 39 and pow(t, 3, w) in fixing and t not in fixing and w - t not in fixing
    assert all(w % p for p in range(2, 44))
    # c(x) = b(t^-1 x) and d(x) = b(t^-2 x): the second row carried once and twice.
    inverse = pow(t, -1, w)
    assert all(c[z] == b[inverse * z % w] and d[z] == b[inverse * inverse * z % w] for z in range(w))
    assert carried_by(a, t, w) == a and carried_by(b, t, w) == c and carried_by(c, t, w) == d
    assert carried_by(d, t, w) == b != c and b != d
    # The first row is constant on the classes of sixteenth powers, which the multipliers and t generate;
    # the second is not.
    sixteenth = {pow(z, 16, w) for z in range(1, w)}
    assert sixteenth == {h * pow(t, k, w) % w for h in fixing for k in range(3)} and len(sixteenth) == 117
    assert all(a[h * z % w] == a[z] for h in sixteenth for z in range(1, w, 97))
    assert any(b[h * z % w] != b[z] for h in sixteenth for z in range(1, 40))
    # 16 classes of nonzero shifts under those maps, and 8 with z -> -z.
    assert skew.tie_classes(x) == 8 and (w - 1) // 117 == 16 and w - 1 not in sixteenth
    # The sum of the four autocorrelations is the same at s and at ts.
    shifts = [1, 2, 3, 5, 7, 11]
    assert autocorrelation_sum(x["rows"], [t * s % w for s in shifts], w) == autocorrelation_sum(x["rows"], shifts, w)
    for change, message in (
        ({"tie": {"multiplier": [t], "chains": [[2, 4, 3]], "fixed": [1]}}, "row 4 is not row 2 carried"),
        ({"tie": {"multiplier": [t], "chains": [[1, 2, 3, 4]]}}, "row 2 is not row 1 carried"),
        ({"tie": {"multiplier": [t], "chains": [[3, 4]], "fixed": [1, 2]}}, "does not close"),
        ({"tie": {"multiplier": [t], "chains": [[2, 3, 4]], "fixed": []}}, "does not sort the rows"),
        ({"tie": {"multiplier": [w - t], "chains": [[2, 3, 4]], "fixed": [1]}}, "row 3 is not row 2 carried"),
        ({"rows": [a, b, c, b]}, "do not add to -4"),
    ):
        with pytest.raises(ValueError, match=message):
            skew.stored_text(x | change, check=False)
    # A chain that closes on the rows needs its power of the multiplier among the multipliers of the rows.
    with pytest.raises(ValueError, match="to the power 3 is not a multiplier of the rows"):
        skew.tie_classes(x | {"multiplier": {"generator": [1], "order": 1}})
    tmp_path = pages
    seen = visible((tmp_path / "orders/skew-7496.html").read_text())
    assert "The rows are tied by the map σ: z ↦ 1823z of G." in seen
    assert (
        "Then the third row is the second carried by σ, the fourth row is the third carried by σ and the first row "
        "carried by σ is itself or itself read backwards."
    ) in seen
    assert "has the first and second rows to choose" in seen and "there are 8 such sets" in seen
    assert "the map z ↦ 491z of G, which has order 39. It has 48 orbits besides {0}." in seen
    assert "all 256 rows of skew type that the map leaves unchanged" in seen
    assert "It is a sample and not a census." in seen and "16,080,018,104 steps" in seen and "1,227 seconds" in seen
    assert "found 4 matches: 2 solutions, each together with the one that has its first row read backwards" in seen
    assert "which gives t = 5 for m = 937, while 7496 = 2³ × 937" in seen
    assert "7495 = 5 × 1499 and 3747 = 3 × 1249 are not prime powers" in seen
    assert "1873 is a prime congruent to 1 modulo 16" in seen and "congruent to 17 modulo 32" in seen
    assert (
        "order 7496 is not among its orders" in seen
        and 'ref-kline2026skew"' in (tmp_path / "orders/skew-7496.html").read_text()
    )
    assert (w % 16, w % 32, 7495, 3747, 7496) == (1, 17, 5 * 1499, 3 * 1249, 2**3 * 937)
    assert all(p % 32 == 17 for p in (1009, 1297, 1489, 1553, w))
    # Its first row read backwards gives the other solution of the pair, with the same other rows.
    twin = [a[0] + a[:0:-1], b, c, d]
    assert twin[0] != a and set(autocorrelation_sum(twin, shifts, w)) == {-4}


def test_tied_orders_above_8000_are_checked_by_their_rows(board, data, states, tmp_path, pages, monkeypatch):
    """Six orders whose matrix the build does not rebuild: the rows, the tie, the notes and the page wording."""
    import math

    from test_site import visible

    import skew

    records = bordered_records(data)
    for order, (w, g, t, first, second, examined) in TIED.items():
        x = records[order]
        a, b, c, d = x["rows"]
        odd = order // 8
        assert x["group"] == [w] and order == 4 * (w + 1) == 8 * odd and odd > 999 and odd % 2 == 1
        assert all(w % p for p in range(2, 73)) and (w % 16, w % 32, w % 48) == (1, 17, 1)
        assert math.prod(first) == order - 1 and math.prod(second) == order // 2 - 1 and len(first) > 1 < len(second)
        fixing = {pow(g, k, w) for k in range((w - 1) // 48)}
        assert x["multiplier"] == {"generator": [g], "order": (w - 1) // 48} and len(fixing) == (w - 1) // 48
        assert x["tie"] == {"multiplier": [t], "chains": [[2, 3, 4]], "fixed": [1]} and skew.tie_classes(x) == 8
        assert pow(t, 3, w) in fixing and t not in fixing and w - t not in fixing
        # c(x) = b(t^-1 x) and d(x) = b(t^-2 x); the first row is unchanged, the second is not.
        inverse = pow(t, -1, w)
        assert all(c[z] == b[inverse * z % w] and d[z] == b[inverse * inverse * z % w] for z in range(w))
        assert carried_by(a, t, w) == a and carried_by(b, t, w) == c != b and carried_by(c, t, w) == d
        # The multipliers and t generate the sixteenth powers, on whose classes the first row is constant.
        assert {h * pow(t, k, w) % w for h in fixing for k in range(3)} == {pow(z, 16, w) for z in range(1, w)}
        assert a[0] == "+" and all(a[w - z] != a[z] for z in range(1, w))
        assert [row.count("+") - row.count("-") for row in x["rows"]] == [1, 1, 1, 1]
        shifts = [1, 2, 3, 5, 7, 11, w - 1, w // 2]
        assert set(autocorrelation_sum(x["rows"], shifts, w)) == {-4}
        # Not a prime of the release cited for the method: neither one of its four nor one its test selects.
        assert w not in {1009, 1297, 1489, 1553, 17, 113, 881, 2129, 2801, 3217, 4721, 6577, 9521}
        seen = visible((pages / f"orders/skew-{order}.html").read_text())
        assert f"The rows are tied by the map σ: z ↦ {t}z of G." in seen and "there are 8 such sets" in seen
        assert f"the map z ↦ {g}z of G, which has order {(w - 1) // 48}. It has 48 orbits besides {{0}}." in seen
        assert f"it had gone through {examined} second rows" in seen and "is not exhaustive" in seen
        assert "It does not rebuild the matrix" in seen and "is the theorem of the sources cited for the array" in seen
        assert "one program rebuilt it from the rows and checked it exactly" in seen
        assert "The check is weaker than for the smaller orders on this board" in seen
        assert f"{order} = 2³ × {odd}" in seen and "stops at m = 999" in seen
        if odd < 2500:
            assert f"lists v = {odd} as undecided" in seen
        else:
            assert f"covers odd v below 2500 only and says nothing about v = {odd}" in seen
        assert f"{w} is a prime congruent to 1 modulo 16, to 17 modulo 32 and to 1 modulo 48" in seen
        assert f"so that release does not give order {order}" in seen
        assert "written from memory of the literature and not from the sources" in seen
        assert "This check is not a proof that no published construction applies." in seen
        assert f"The sha256 of that text is {x['sha256']}" in seen and "Download the matrix" not in seen
    assert [o // 8 for o in TIED][:7] == [1849, 2089, 2137, 2281, 2329, 2617, 2761]
    # Orders 15176 and 25928 have the shape m'(m' - 1)(m - 1) of the lemma of wallis1973note only with
    # m' = 8, and its condition, a skew-Hadamard matrix of order (m - 1)m'/m, fails: that is not an integer.
    for order, c in ((15176, 271), (25928, 463)):
        shapes = [(k, order // (k * (k - 1)) + 1) for k in range(2, 200) if order % (k * (k - 1)) == 0]
        assert shapes == [(2, order // 2 + 1), (8, c + 1)] and (order // 2 + 1) % 2 == 1
        assert (c + 1) % 4 == 0 and (c * 8) % (c + 1) != 0
        seen = visible((pages / f"orders/skew-{order}.html").read_text())
        assert (
            f"only for m′ = 8 and m = {c + 1}, since m′ = 2 would need the odd number" in seen
            and f"{c} × 8/{c + 1} is not an integer" in seen
        )
        assert "We read the lemma in the paper." in seen
    assert "m′(m′ − 1)(m − 1)" not in visible((pages / "orders/skew-28232.html").read_text())
    assert [k for k in range(2, 200) if 28232 % (k * (k - 1)) == 0] == [2]
    # The build checks the rows of such a record and writes them; it does not rebuild the matrix.
    monkeypatch.setattr(skew, "bordered_text", lambda *args: pytest.fail("the build rebuilt a matrix above order 8000"))
    (tmp_path / "matrices").mkdir()
    for order in (9672, 20936):
        site_build().write_above_matrix(tmp_path, records[order])
        assert (tmp_path / skew.rows_file_name(order)).read_text().split() == records[order]["rows"]
        assert not (tmp_path / skew.file_name(order)).exists()
    with pytest.raises(ValueError, match="do not add to -4"):
        rows = records[20936]["rows"]
        site_build().write_above_matrix(tmp_path, records[20936] | {"rows": [*rows[:3], rows[1]]})
    assert not skew.rebuilt_in_build(8001) and skew.rebuilt_in_build(7496)


# Orders above the range of the table of least known orders, with the prime q = n/4 - 1, the odd part,
# the factors of n - 1 and of n/2 - 1, and the number of solutions of the complete search.
ABOVE_TABLE = {
    9672: (2417, 1209, (19, 509), (5, 967), 768),
    10376: (2593, 1297, (5, 5, 5, 83), (3, 7, 13, 19), 128),
    10440: (2609, 1305, (11, 13, 73), (17, 307), 768),
    12360: (3089, 1545, (17, 727), (37, 167), 384),
}


def test_orders_above_the_table_say_how_weak_the_literature_check_is(board, data, states, tmp_path, pages):
    """The four orders whose odd part is above 999: the rows, the arithmetic of their notes and the page wording."""
    import math

    from test_site import visible

    import skew

    records = bordered_records(data)
    tmp_path = pages
    for order, (q, odd, first, second, solutions) in ABOVE_TABLE.items():
        x = records[order]
        assert x["group"] == [q] and order == 4 * (q + 1) == 8 * odd and odd > 999 and odd % 2 == 1
        assert all(q % p for p in range(2, 60)) and q % 16 == 1
        assert math.prod(first) == order - 1 and math.prod(second) == order // 2 - 1
        assert len(set(first)) > 1 and len(set(second)) > 1
        g, h = x["multiplier"]["generator"][0], x["multiplier"]["order"]
        fixing = {pow(g, k, q) for k in range(h)}
        assert len(fixing) == h and all(row[t * z % q] == row[z] for row in x["rows"] for t in (g,) for z in range(q))
        page = (tmp_path / f"orders/skew-{order}.html").read_text()
        seen = visible(page)
        if order == 10376:
            # 32 classes, and the first two rows carried to the other two by 918, whose square is -1.
            assert (q - 1) // h == 32 and q % 32 == 1 and 918 * 918 % q == q - 1
            assert x["tie"] == {"multiplier": [918], "chains": [[1, 3], [2, 4]]} and skew.tie_classes(x) == 8
            assert carried_by(x["rows"][0], 918, q) == x["rows"][2] and carried_by(x["rows"][1], 918, q) == x["rows"][3]
            assert "The rows are tied by the map σ: z ↦ 918z of G." in seen and "there are 8 such sets" in seen
            assert "all 65,536 rows of skew type and all 601,080,390 rows of sum 1" in seen
            assert "2593 is congruent to 1 modulo 32" in seen
        else:
            # The orbits are the 16 classes of sixteenth powers, and q is congruent to 17 modulo 32.
            assert fixing == {pow(z, 16, q) for z in range(1, q)} and (q - 1) // h == 16 and q % 32 == 17
            assert "tie" not in x and "tied by the map" not in seen
            assert f"the 16 classes of sixteenth powers in the field of {q} elements" in seen
            assert "256 rows, and every such row of sum 1, 12,870 rows" in seen
            assert f"{q} is such a prime; it is not one of those four" in seen
            assert "the method used here is the one it describes" in seen
        assert f"gives {solutions} solutions" in seen or f"It found {solutions} solutions" in seen
        assert "The check is weaker than for the smaller orders on this board" in seen
        assert f"{order} = 2³ × {odd}" in seen and "stops at m = 999" in seen
        assert "no table of known skew-Hadamard orders that we read covers this odd part at this order" in seen
        assert f"lists v = {odd} as undecided" in seen and f"nor its half {order // 2}" in seen
        assert f"{q} is a prime congruent to 1 modulo 16" in seen
        assert "A web search for the order found nothing." in seen
        assert "This check is not a proof that no published construction applies." in seen
        assert "The result has not been reviewed." in seen and "does not claim priority" in seen
        for key in ("djokovic2025census", "kline2026skew", "kishan2026skew", "cati2024database"):
            assert f'href="../references.html#ref-{key}"' in page, key
        assert not skew.has_download(order) and not skew.rebuilt_in_build(order)
        assert "It does not rebuild the matrix" in seen and "the build checks the rows" in seen
    # None of the primes is one that the release cited for the method treats or selects.
    assert not {q for q, *_ in ABOVE_TABLE.values()} & {1009, 1297, 1489, 1553, 17, 113, 881, 2129, 2801, 3217}
    assert "lists v = 937 as undecided" in visible((tmp_path / "orders/skew-7496.html").read_text())


def test_orders_found_over_the_classes_of_32nd_powers(data, pages):
    """Orders 8072 and 8328: the rows, the arithmetic of their notes, the credit and the page wording."""
    import math

    from test_site import visible

    import skew

    records = bordered_records(data)
    before = site_build().NEW_RESULT_BEFORE
    least = {8072: "smallest known: 2²³ × 1009", 8328: "smallest known: 2⁵ × 1041"}
    for order, (w, odd, t, first, second, sources, lengths) in POWER_CLASSES.items():
        x = records[order]
        assert x["group"] == [w] and order == 4 * (w + 1) == 8 * odd and odd > 999 and odd % 2 == 1
        assert all(w % p for p in range(2, math.isqrt(w) + 1)) and w % 64 == 33
        assert x["contributors"] == [{"name": "vxvware", "github": "vxvware"}, {"name": "Claude (Anthropic)"}]
        # The multiplier fixes every row, and its orbits besides {0} are the 32 classes of 32nd powers.
        g, h = x["multiplier"]["generator"][0], x["multiplier"]["order"]
        fixing = {pow(g, k, w) for k in range(h)}
        assert len(fixing) == h == (w - 1) // 32 and fixing == {pow(z, 32, w) for z in range(1, w)}
        assert all(row[g * z % w] == row[z] for row in x["rows"] for z in range(w))
        assert math.comb(32, 16) == 601080390 and 2**16 == 65536
        # The arithmetic of the note: no prime power gives the order, the census leaves every order 2^s x odd
        # up to 10,000 open, and the doubles, products and quadruples that would give it are of open orders.
        assert math.prod(first) == order - 1 and math.prod(second) == order // 2 - 1
        assert len(set(first)) > 1 and len(set(second)) > 1
        assert 2**t * odd > 10000
        pairs = [(m, 2 * order // m) for m in range(4, math.isqrt(2 * order) + 1, 4) if (2 * order) % m == 0]
        assert sorted(n for _, n in pairs if n % 4 == 0) == sorted(sources)
        # The double comes from order 4 x odd, which the census leaves open since t > 2.
        assert t > 2 and (4 * odd in sources) == (order == 8 * odd)
        # Kline's construction gives order 2u(q + 1) for odd u and a prime q congruent to 3 modulo 4.
        half = order // 2
        prime = [q for q in range(3, half) if q % 4 == 3 and all(q % p for p in range(2, math.isqrt(q) + 1))]
        kline = sorted(half // (q + 1) for q in prime if half % (q + 1) == 0 and half // (q + 1) % 2)
        assert kline == list(lengths) and all(4 * u in sources for u in lengths)
        assert before["Skew-Hadamard", order] == least[order]
        page = (pages / f"orders/skew-{order}.html").read_text()
        seen = visible(page)
        assert "found on 2026-12-28 by vxvware and Claude (Anthropic) with a computer search" in seen
        assert f"the 32 classes of 32nd powers in the field of {w} elements" in seen
        assert "601,080,390 rows" in seen and "stops at its first solution" in seen
        assert f"gives t = {t} for v = {odd}" in seen and f"{order} = 2³ × {odd}" in seen
        assert f"{w} is a prime congruent to 33 modulo 64" in seen
        assert "The result has not been reviewed." in seen and "does not claim priority" in seen
        for key in ("djokovic2026skew", "momihara2019constructions", "kline2026real", "kishan2026skew"):
            assert f'href="../references.html#ref-{key}"' in page, key
        assert not skew.has_download(order) and not skew.rebuilt_in_build(order)


def test_order_5392_is_the_bordered_eight_block_array_of_its_rows(data):
    """The found matrix of order 5392, rebuilt a second way from shift matrices, Kronecker products and the pattern."""
    import hashlib

    import numpy as np

    import skew

    x = above_records(data)[5392]
    rows, w = x["rows"], 673
    assert "file" not in x and x["origin"] == "found" and x["date"] == "2026-11-25"
    assert x["parameters"] == {"group_order": w, "group": "Z_673"} and x["sources"][:2] == [
        "wallis1972some",
        "kotsireas2008new",
    ]
    text = skew.stored_text(x, check=False)
    assert text == skew.found_text(x) and hashlib.sha256(text.encode()).hexdigest() == x["sha256"]
    h, names = eight_block_matrix(rows)
    assert h.shape == (5392, 5392) and as_text(h) == text.encode()
    # Entries are 1 and -1 and the order is below 2^24, so the float32 products are exact integers.
    h = h.astype(np.float32)
    identity = np.eye(5392, dtype=np.float32)
    assert np.array_equal(h + h.T, 2 * identity)
    assert np.array_equal(h @ h.T, 5392 * identity)
    del h, identity
    # What the record says of the rows, and the steps of the page's argument for this matrix.
    assert x["row_sums"] == [1] * 8 and set(autocorrelations(rows)) == {-8}
    assert rows[0][0] == "+" and all(rows[0][w - j] != rows[0][j] for j in range(1, w))
    assert all(r[w - j] == r[j] for r in rows[1:] for j in range(1, w))
    assert x["multiplier"] == {"generator": 208, "order": 21}
    assert pow(208, 21, w) == 1 and all(pow(208, k, w) != 1 for k in range(1, 21))
    assert all(r[208 * j % w] == r[j] for r in rows for j in range(w))
    blocks = [names[f"X{k}"].astype(np.float32) for k in range(1, 9)]
    assert np.array_equal(sum(m @ m.T for m in blocks), 5392 * np.eye(w, dtype=np.float32) - 8)
    assert all(np.array_equal(m @ n.T, n @ m.T) for m in blocks for n in blocks)
    assert all((m.sum(axis=1) == 1).all() for m in blocks)
    # 673 is prime, and the arithmetic of the note.
    assert all(w % p for p in range(2, 26)) and w % 16 == 1 and w == 2 * 337 - 1
    assert (5391, 2695, 1347, 5392) == (9 * 599, 5 * 7**2 * 11, 3 * 449, 2**4 * 337)


def test_page_of_order_5392_says_the_array_is_not_from_a_published_source(board, data, states, tmp_path, pages):
    from test_site import SLUGS, visible

    tmp_path = pages
    page = (tmp_path / "orders/skew-5392.html").read_text()
    seen = visible(page)
    assert "Order 5392 is above the range of the board, which has a row for every order up to 1200" in seen
    assert "Construction: Bordered eight-block array, group of order 673, Z_673" in seen
    # The page says once, not twice, that the array was not found in the sources read.
    assert "We did not find this array in the sources we read" not in seen
    assert "We did not find an eight-block bordered skew array in the sources we read" in seen
    assert "checked exactly at orders 48, 80, 96, 112, 496, 592 and 784" in seen
    assert "The statement that this matrix is skew-Hadamard rests on the exact check of the build." in seen
    assert "The argument that follows is ours and has not been reviewed." in seen
    assert "The matrix H of order 5392 = 8(673 + 1) has four parts." in seen
    assert "these eight products add to 5392I − 8J" in seen and "gives 8I + 8 × 673I = 5392I" in seen
    assert "the subgroup of order 21 generated by 208" in seen and "It has 32 orbits besides {0}." in seen
    assert "−X8 −X7  X6  X5 −X4 −X3  X2  X1</pre>" in page and "  Sᵀ       S ⊗ eᵀ\n −Sᵀ ⊗ e   P" in page
    assert all(line in page for line in above_records(data)[5392]["rows"])
    assert "The repository holds the eight rows and the sha256 of the matrix file, not the file" in seen
    assert "The result has not been reviewed." in seen and "does not claim priority" in seen
    assert "which gives t = 18 for m = 337, while 5392 = 2⁴ × 337" in seen
    assert "5391 = 9 × 599, 2695 = 5 × 7² × 11 and 1347 = 3 × 449 are not prime powers" in seen
    assert "is not a proof that no published construction applies" in seen
    assert 'href="../matrices/skew-5392.txt" download' in page
    for key in (
        "wallis1972some",
        "kotsireas2008new",
        "cati2024database",
        "kishan2026skew",
        "momihara2019constructions",
    ):
        assert f'href="../references.html#ref-{key}"' in page, key
    assert not re.search(SLUGS, seen) and "—" not in seen and "[@" not in seen and "to our knowledge" not in seen


def test_found_order_is_marked_as_a_new_result_of_the_board(data, states, blocks):
    info = states[808]["skew-hadamard"]
    assert info["state"] == "verified" and info["listed_open"] and orders.found(info)
    assert 808 not in data["types"]["skew-hadamard"]["open"]
    cell = orders.grid_cells(202, states).split("<td")[2]
    assert 'data-state="verified"' in cell and 'href="orders/skew-808.html"' in cell
    assert '<span class="participant" title="New result"></span>' in cell
    assert "new result of this board" in cell and 'data-origins="participant-result"' in cell
    assert "this one dates from 2026-11-25" in cell
    # Order 712 is marked through the featured result at 356, which the build passes in.
    assert 'class="participant"' not in orders.grid_cells(178, states).split("<td")[2]
    block, keys = blocks[808]
    assert "Construction: 8-Williamson array, v = 101, Z_101 " in block
    assert " A −B −C −D −E −F −G −H\n B  A −D  C −F  E  H −G\n" in block
    assert "in order, each multiplied by −1" in block and "here row 4 begins with −1" in block
    assert "{1, 36, 84, 87, 95}, the subgroup of order 5 generated by 36" in block
    assert "The row sums are 1, 1, 1, 19, 21, 1, 1, 1, and their squares add to 808." in block
    assert "The build rebuilds the matrix from the eight rows" in block
    assert "The result has not been reviewed." in block and "does not claim priority" in block
    assert "on 2026-11-25 found no earlier skew-Hadamard matrix of order 808" in block
    assert all(line in block for line in found_record(data)["rows"])
    assert {"kotsireas2008new", "sage2026unknown", "cati2024database", "kishan2026skew"} <= keys
    assert "not a Goethals–Seidel quadruple" in block and "to our knowledge" not in block


def test_intro_is_one_sentence(data):
    text = orders.intro(data)
    assert text.startswith("For each block order n") and text.count(". ") == 0 and text.endswith(".")


def test_front_page_has_no_orders_page_or_box():
    source = (ROOT / "site/build.py").read_text()
    assert "orders.intro(ORDERS)" in source and "orders.box" not in source
    assert "orders.html" not in source and not hasattr(orders, "page")
    for name in ("README.md", "TRACKS.md", "notes/board-operations.md"):
        text = (ROOT / name).read_text()
        assert "orders.html" not in text and "#open-orders" not in text, name


def test_grid_columns_agree_with_the_data_file(data, states):
    for n in range(1, 301):
        found = cells(orders.grid_cells(n, states))
        assert [name for _, name, *_ in found] == list(orders.TYPES)
        for classes, name, order, state, text in found:
            assert int(order) == 4 * n and text == str(4 * n)
            t = data["types"][name]
            if state == "open":
                assert 4 * n in t["open"]
            elif state == "known":
                assert name in ("hadamard", orders.SYMMETRIC) and 4 * n not in t["open"]
            elif state == "verified":
                assert 4 * n not in t["open"] and not states[4 * n][name]["entries"]
                assert states[4 * n]["skew-hadamard"]["state"] == "verified"
            else:
                assert state == "board" and states[4 * n][name]["entries"]
            assert classes == orders.STATES[state][1]
        hrefs = re.findall(r'href="([^"]+)"', orders.grid_cells(n, states))
        if states[4 * n]["hadamard"]["state"] == "verified":
            # The Hadamard order is held as a stored skew-Hadamard matrix and links to its page.
            assert hrefs[0] == hrefs[1] == orders.order_href(n, "skew-hadamard")
        elif n % 2:
            # Each order cell links to the board cell of n for its type.
            assert hrefs == [
                f"cells/n{n}-general.html",
                f"cells/n{n}-skew-sds.html",
                f"cells/n{n}-general.html#symmetric",
            ]
        else:
            # No quadruple has a skew block at even n: the skew-Hadamard order has its own page.
            assert hrefs == [
                f"cells/n{n}-general.html",
                f"orders/skew-{4 * n}.html",
                f"cells/n{n}-general.html#symmetric",
            ]
    row = {name: (state, text) for _, name, _, state, text in cells(orders.grid_cells(89, states))}
    assert row == {
        "hadamard": ("board", "356"),
        "skew-hadamard": ("board", "356"),
        "symmetric-hadamard": ("known", "356"),
    }
    assert all(orders.has_cell(n, track) for n in (1, 131, 133, 299) for track in TRACKS)
    assert [t for t in TRACKS if orders.has_cell(300, t)] == list(orders.EVEN_TRACKS) == list(EVEN_TRACKS)
    assert not orders.has_cell(301, "williamson") and orders.BOARD_MAX_N == BOARD_MAX_N == 300


def test_orders_listed_without_a_matrix_say_so_in_the_tooltip(data, states):
    """An order none of the cited sources gives a matrix of and that now has one says so, with the date."""
    t = data["types"]["skew-hadamard"]
    filled = {o for record in t["since"] for o in record["orders"]}
    assert {356, 476, 712, 952, 820, 996} <= filled
    for n in range(1, 301):
        skew_cell = orders.grid_cells(n, states).split("<td")[2]
        assert 'class="since"' not in skew_cell and "filled since" not in skew_cell
        if 4 * n in filled:
            date = next(record["date"] for record in t["since"] if 4 * n in record["orders"])
            assert (
                f"none of the cited sources gives a matrix of this order, and this one dates from {date}" in skew_cell
            )
    assert states[668]["hadamard"]["state"] == "known"


def test_hadamard_cells_count_stored_skew_matrices(states):
    """No Hadamard cell says nothing is held at an order where a skew-Hadamard matrix is stored."""
    stored = {x["order"] for x in orders.load_matrices()["matrices"]}
    assert {808, 856} <= stored
    for n in range(1, orders.BOARD_MAX_N + 1):
        cell = orders.grid_cells(n, states).split("<td")[1]
        assert 'data-type="hadamard"' in cell
        if 4 * n in stored:
            assert "not held on this board" not in cell, n
            assert states[4 * n]["hadamard"]["state"] in ("board", "verified"), n
            if states[4 * n]["hadamard"]["state"] == "verified":
                assert orders.HELD_AS_SKEW in cell and f'href="{orders.order_href(n, "skew-hadamard")}"' in cell


def test_unresolved_skew_cells_with_a_known_order(board, states):
    d, r, b = board
    by_cell = {(c["n"], c["stratum"]): c for c in summary(d, r, b)["cells"]}
    # An unresolved cell for quadruples with a skew block does not make its order
    # open: the order has a checked matrix whenever the sources do not list it as open.
    for n in range(1, orders.BOARD_MAX_N + 1, 2):
        if by_cell[n, "skew-sds"]["status"] == "unresolved" and not states[4 * n]["skew-hadamard"]["listed_open"]:
            assert states[4 * n]["skew-hadamard"]["state"] == "verified"


def test_track_labels_and_groups():
    module = site_build()
    assert module.TRACK_LABELS["skew-sds"] == "With a skew block"
    assert module.TRACK_LABELS["general"] == "Any"
    assert tuple(module.TRACK_LABELS) == TRACKS
    assert module.EXISTENCE_GROUP == "matrix of order 4n"
    assert module.TRACK_GROUP == "cyclic Goethals–Seidel quadruples at n, by family"


def test_front_page_grid_merges_the_order_and_track_columns(board, states):
    module = site_build()
    d, r, b = board
    stats = summary(d, r, b)
    head, rows, options = module.grid(stats, r)
    # n, the three order columns, then the four named families; the tracks for
    # any quadruple and for a skew block have no columns of their own.
    columns = re.findall(r'<th scope="col"[^>]*>([^<]*)</th>', head)
    assert columns == ["n", *orders.TYPES] + [module.TRACK_LABELS[x] for x in module.PRIMARY]
    assert f'colspan="{len(orders.TYPES)}" class="group">{module.EXISTENCE_GROUP}' in head
    assert "With a skew block<" not in head and ">Any<" not in head
    # The column filter offers every column, the two tracks through their order columns.
    values = re.findall(r'<option value="([a-z-]+)">', options)
    assert values == ["general", "skew-sds", orders.SYMMETRIC, *module.PRIMARY]
    by_cell = {(c["n"], c["stratum"]): c for c in stats["cells"]}
    marked = module.new_cells(stats, r)
    by_n = {int(re.match(r'<tr data-n="(\d+)"', row).group(1)): row for row in rows.split("</tr>") if row}
    assert list(by_n) == list(range(1, 301))
    for n in range(1, orders.BOARD_MAX_N + 1, 2):
        row = by_n[n]
        assert "data-extra" not in row
        found = {name: (classes, state) for classes, name, _, state, _ in cells(row)}
        assert {name: state for name, (_, state) in found.items()} == {
            name: states[4 * n][name]["state"] for name in orders.TYPES
        }
        hrefs = re.findall(r'href="([^"]+)"', row)
        # A Hadamard order held as a stored skew-Hadamard matrix links to the skew-Hadamard cell.
        first = "skew-sds" if states[4 * n]["hadamard"]["state"] == "verified" else "general"
        assert hrefs == [
            f"cells/n{n}-{first}.html",
            f"cells/n{n}-skew-sds.html",
            f"cells/n{n}-general.html#symmetric",
            *(f"cells/n{n}-{t}.html" for t in module.PRIMARY),
        ]
        tracks = re.findall(r'data-track="([a-z-]+)"', row)
        assert tracks == ["general", "skew-sds", orders.SYMMETRIC, *module.PRIMARY]
        # Markers of the merged tracks sit on the order cells.
        cells_html = row.split("<td")[2:]
        assert ('class="participant"' in cells_html.pop(2)) == (n in (247, 259, 267))
        for track, html in zip(("general", "skew-sds", *module.PRIMARY), cells_html, strict=False):
            assert ('class="participant"' in html) == ((track, n) in marked), (n, track)
            c = by_cell[n, track]
            assert f'data-status="{c["status"]}"' in html
            if c["contradicted"]:
                assert "contradicted" in html.split('"')[1]
    row = by_n
    # A row whose cyclic skew cell is unresolved while the order has a matrix by another construction.
    n = open_skew_row(board, states)
    found = {name: (state, text) for _, name, _, state, text in cells(row[n])}
    assert found["skew-hadamard"] == ("verified", str(4 * n))
    assert 'data-status="unresolved"' in row[n].split("<td")[3]
    assert row[89].split("<td")[3].count('class="participant"') == 1
    # An even row: the three order cells, a Williamson board cell, and the three families with a skew block
    # marked impossible. No row has a cell without a state.
    assert "data-extra" not in rows and ">·<" not in rows and "Not tracked" not in rows
    for n in (2, 132, 300):
        even = by_n[n]
        assert {name: state for _, name, _, state, _ in cells(even)} == {
            name: states[4 * n][name]["state"] for name in orders.TYPES
        }
        assert re.findall(r'data-track="([a-z-]+)"', even) == [
            "general",
            "skew-sds",
            orders.SYMMETRIC,
            *module.PRIMARY,
        ]
        assert re.findall(r'href="([^"]+)"', even) == [
            f"cells/n{n}-general.html",
            f"orders/skew-{4 * n}.html",
            f"cells/n{n}-general.html#symmetric",
            f"cells/n{n}-williamson.html",
        ]
        assert even.count('class="blank impossible"') == 3 and even.count(">×</td>") == 3
    for n in range(1, 301):
        assert by_n[n].count('class="blank impossible"') == (0 if n % 2 else 3)
        assert by_n[n].count("<td") == 8

    def family(n, track, by_n=by_n):
        """The text of a family cell and its tooltip."""
        html = by_n[n].split("<td")[5 + module.PRIMARY.index(track)]
        return re.search(r">([^<]*)(?:<span[^>]*></span>)?</a>", html).group(1), re.search(
            r'title="([^"]*)"', html
        ).group(1)

    # Even n: the board's own equiv-v1 count where it enumerated the order, with the published count in the
    # tooltip. The module's board skips the replays, so the ten censuses are replayed here.
    quads = {ident: x for ident, x in r.items() if x["type"] == "quadruple"}
    replayed = dict(r)
    for n in range(2, 21, 2):
        ident = f"williamson-n{n}"
        assert family(n, "williamson")[0].endswith("+")
        replayed[ident] = r[ident] | census_engine.verify(d[ident], quads)
    full = module.grid(summary(d, replayed, b), replayed)[1]
    full = {int(re.match(r'<tr data-n="(\d+)"', row).group(1)): row for row in full.split("</tr>") if row}
    counts = [int(family(n, "williamson", full)[0]) for n in range(2, 21, 2)]
    assert counts == [1, 5, 4, 5, 12, 36, 76, 27, 540, 412]
    assert "23 classes published, under an equivalence that merges more" in family(18, "williamson", full)[1]
    # Published and not on the board: the count stays in the tooltip, since it is not an equiv-v1 count.
    text, tip = family(64, "williamson")
    assert text == "69,960+" and "69,960 classes published" in tip
    # The same cell without quadruples on the board says so, whatever the board holds today.
    bare = by_cell[64, "williamson"] | {
        "quadruples": [],
        "censuses": [],
        "catalogues": [],
        "artifact_status": "published-not-imported",
    }
    assert "the board holds no quadruple of this type yet" in module.grid_cell(bare, set(), r)["accessible"]
    assert family(128, "williamson")[0] == "1+" and "classes published" not in family(128, "williamson")[1]
    # Open: no source the board cites gives one, which is all the tooltip says.
    for n, track in ((94, "williamson"), (106, "williamson"), (133, "williamson"), (133, "best"), (299, "good")):
        text, tip = family(n, track)
        assert text == "?" and tip.endswith("no quadruple of this type is known to us in the cited sources"), (n, track)
    # Past 131: the constructed families are verified cells, and best cells follow the square rule.
    assert family(135, "williamson")[0] == family(297, "williamson")[0] == family(135, "kkss")[0] == "1+"
    assert family(299, "best")[0] == "×" and family(137, "kkss")[0] in ("×", "?")
    assert by_n[178].count('class="participant"') == 1
    # A best cell where 4n - 3 is not a square is empty by a theorem and shows the cross, not a zero.
    assert ">×</a>" in row[5] and ">×</a>" not in row[7]
    # An open order off the board reads as a research target in the status filter.
    assert 'data-state="open" data-track="skew-sds" data-status="unresolved"' in by_n[101]
    assert 'data-state="verified" data-track="skew-sds" data-status="exists"' in by_n[2]


def test_default_view_shows_every_row_and_through_n_shortens_it():
    source = (ROOT / "site/build.py").read_text()
    assert '<option>131</option><option selected value="{orders.BOARD_MAX_N}">' in source
    assert ", every n</option></select>" in source
    # Every row has cells, so no row is hidden for lack of them, and the legend has no item for an untracked cell.
    assert "untracked" not in source and "untracked" not in (ROOT / "site/style.css").read_text()
    script = (ROOT / "site/app.js").read_text()
    assert "data-extra" not in script and "\nfilter();\n" in script
    assert "if(td.classList.contains('blank'))continue;" in script


def test_order_cell_shows_only_the_order():
    info = {"state": "board", "listed_open": False}
    board = {"hadamard": {"count": "588 classes"}, "skew-hadamard": {"count": "247 classes"}}
    held = orders.grid_cells(13, {52: dict.fromkeys(orders.TYPES, info)}, board=board)
    assert [text for *_, text in cells(held)] == ["52", "52", "52"]
    assert "<span>52</span>" in held and 'class="classes"' not in held
    # The class count stays in the tooltip while the board holds the matrix.
    assert "; 588 classes" in held and "; 247 classes" in held
    known = {"state": "known", "listed_open": False}
    other = orders.grid_cells(13, {52: dict.fromkeys(orders.TYPES, known)}, board=board)
    assert "classes" not in other
    source = (ROOT / "site/build.py").read_text() + (ROOT / "site/style.css").read_text()
    assert "count-key" not in source and ".classes" not in source


def test_cell_page_lists_the_quadruples_before_a_restricted_obstruction(board):
    module = site_build()
    d, r, b = board
    cell = next(c for c in summary(d, r, b)["cells"] if (c["n"], c["stratum"]) == (89, "skew-sds"))
    page = module.cell_page(cell, d, r)
    assert "n = 89 · With a skew block" in page
    found = page.index("Eleven skew quadruples at n = 89")
    obstruction = page.index("Rules out one restricted family at n = 89 only")
    assert found < obstruction


def test_new_skew_order_carries_the_new_result_marker():
    import importlib.util
    import pathlib

    spec = importlib.util.spec_from_file_location(
        "orders_for_marker", pathlib.Path(__file__).parents[1] / "site" / "orders.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    info = {"state": "board", "listed_open": True}
    states = {356: dict.fromkeys(module.TYPES, info)}
    marked = module.grid_cells(89, states, {89})
    plain = module.grid_cells(89, states)
    assert marked.count('class="participant"') == 1 and 'class="participant"' not in plain
    assert marked.index('data-type="skew-hadamard"') < marked.index('class="participant"')


def test_no_page_lists_the_skew_orders():
    """The grid carries the skew-Hadamard orders; the separate page and its script are gone."""
    import skew

    source = (ROOT / "site/build.py").read_text()
    assert 'skew.html">' not in source and "skew orders" not in source
    # The build copies no skew.js and removes the two files an older build left in the output.
    assert source.count('"skew.js"') == source.count('"skew.html"') == 1 and "unlink(missing_ok=True)" in source
    assert not (ROOT / "site/skew.js").exists() and not hasattr(skew, "page")


@pytest.fixture(scope="module")
def blocks(data, states):
    """The matrix block of every skew-Hadamard order, with the keys it cites."""
    import skew

    bib = Bibliography()
    stored = orders.validate_matrices(orders.load_matrices(), data, bib)
    chosen = skew.chosen_entries(states)
    return {
        order: skew.matrix_block(data, order, s["skew-hadamard"], stored, chosen, bib) for order, s in states.items()
    }


def test_matrix_block_states_the_construction_and_links_the_file(data, states, blocks):
    import skew

    bib = Bibliography()
    t = data["types"]["skew-hadamard"]
    chosen = skew.chosen_entries(states)
    assert len(blocks) == 300
    for order, (block, keys) in blocks.items():
        state = states[order]["skew-hadamard"]["state"]
        assert block.startswith(f"<h2>Matrix of order {order}</h2>")
        assert f'<span class="tag">{orders.STATES[state][0]}</span>' in block
        assert "[@" not in block and "—" not in block and "reported" not in block
        assert keys <= set(bib.entries) and 'class="cite"' in block
        assert (f'href="../matrices/skew-{order}.txt" download' in block) == (state != "open"), order
        if state == "open":
            assert order in t["open"] and keys == set(t["listed_open_sources"])
            assert "only relative to these sources" in block and "priority" in block
        elif state == "board":
            assert chosen[order] == min(states[order]["skew-hadamard"]["entries"])
            assert f'href="../entries/{chosen[order]}.html"' in block and "Goethals–Seidel array" in block
        else:
            assert "Construction: " in block
    filled = {o for record in t["since"] for o in record["orders"]}
    for order, (block, _) in blocks.items():
        assert "filled since" not in block
        assert ("This one dates from 20" in block) == (order in filled), order
    assert "Construction: Paley I, q = 7 " in blocks[8][0]
    assert "generated with SageMath" in blocks[8][0] and "hadamard_matrix_paleyI" in blocks[8][0]
    assert "Doubling of a matrix of order 92 (Good matrices)" in blocks[184][0] and "is not cited" in blocks[184][0]
    assert "doubling of the board's matrix of order 356" in blocks[712][0]
    assert "doubling of the board's matrix of order 476" in blocks[952][0]
    assert "No source read" not in blocks[712][0]
    for order in (820, 996, 1148):
        if states[order]["skew-hadamard"]["state"] == "board":
            continue
        assert "The source is a software repository, not peer reviewed." in blocks[order][0]
        assert "kishan2026skew" in blocks[order][1]
    assert "passagemath2026combinat" in blocks[8][1] and "passagemath2026combinat" not in blocks[820][1]


def test_inconsistent_matrix_records_are_rejected(data):
    of = lambda m, order: next(x for x in m if x["order"] == order)  # noqa: E731
    bib = Bibliography()
    doc = orders.load_matrices()
    assert len(orders.validate_matrices(doc, data, bib)) == len(doc["matrices"])
    for change in (
        lambda m: m.append(dict(m[0])),
        lambda m: m[0].update(order=404, file="matrices/skew/skew-404.txt.xz"),
        lambda m: m[0].update(sources=["nobody1900nothing"]),
        lambda m: m[0].update(origin="memory"),
        lambda m: m[0].update(file="matrices/skew/other.txt.xz"),
        lambda m: next(x for x in m if x["origin"] == "found").pop("rows"),
        lambda m: next(x for x in m if x["origin"] == "found").update(date="2026-11-24"),
        lambda m: next(x for x in m if x["origin"] == "found").update(software="kishan2026skew"),
        lambda m: m.remove(next(x for x in m if x["origin"] == "found")),
        lambda m: m[0].update(origin="found"),
        # An order above the range is a found matrix without a file, with the fields of its array.
        lambda m: of(m, 5336).update(file="matrices/skew/skew-5336.txt.xz"),
        lambda m: of(m, 5336).update(origin="repository", software="kishan2026skew"),
        lambda m: of(m, 5336).pop("group"),
        lambda m: of(m, 5336).pop("array"),
        lambda m: of(m, 5336).update(array="other"),
        lambda m: of(m, 5336).update(order=5338),
        lambda m: of(m, 5336).update(order=1416),
        lambda m: of(m, 5392).pop("derivation"),
        lambda m: of(m, 5392).update(file="matrices/skew/skew-5392.txt.xz"),
        lambda m: m[0].pop("file"),
        lambda m: next(x for x in m if x["origin"] == "found").pop("block_signs"),
        # A matrix from Kline's construction names its deposit and has the census and Kline's releases first.
        lambda m: of(m, 3880).pop("deposit"),
        lambda m: of(m, 3880).update(deposit="nobody1900nothing"),
        lambda m: of(m, 3880).update(sources=["kline2026odd", "kline2026real", "djokovic2026skew"]),
        lambda m: of(m, 1416).update(array="quaternary", deposit="demessieres2026skew"),
        # A bordered matrix from classes names its report, and after the array the releases that give its rows.
        lambda m: of(m, 9608).pop("report"),
        lambda m: of(m, 9608).pop("classes"),
        lambda m: of(m, 9608).update(report="nobody1900nothing"),
        lambda m: of(m, 9608).update(sources=["wallis1972some", "momihara2019constructions"]),
        lambda m: of(m, 9608).update(array="bordered8", derivation="none"),
    ):
        broken = copy.deepcopy(doc)
        change(broken["matrices"])
        with pytest.raises(ValueError):
            orders.validate_matrices(broken, data, bib)
    # A found matrix needs its record of status found in the orders file, and that record a source.
    unlisted = copy.deepcopy(data)
    since = unlisted["types"]["skew-hadamard"]["since"]
    record = next(x for x in since if x["status"] == "found")
    record["status"] = "reported"
    with pytest.raises(ValueError, match="found in one of the two baseline files only"):
        orders.validate_matrices(doc, unlisted, bib)
    record.update(status="found", sources=[])
    with pytest.raises(ValueError, match="names a source"):
        orders.validate(unlisted, bib)


def test_stored_matrix_with_a_wrong_digest_or_a_changed_entry_is_rejected(data, tmp_path, monkeypatch):
    import lzma

    import skew

    record = dict(orders.load_matrices()["matrices"][0])
    text = skew.stored_text(record)
    assert skew.check_skew_text(text) == record["order"]
    with pytest.raises(ValueError, match="sha256"):
        skew.stored_text(record | {"sha256": "0" * 64}, check=False)
    # A changed matrix whose record carries the digest of the changed text fails the exact check.
    import hashlib

    changed = ("-" if text[1] == "+" else "+").join((text[:1], text[2:])).encode()
    monkeypatch.setattr(skew, "ROOT", tmp_path)
    (tmp_path / "bad.txt.xz").write_bytes(lzma.compress(changed))
    bad = record | {"file": "bad.txt.xz", "sha256": hashlib.sha256(changed).hexdigest()}
    assert skew.stored_text(bad, check=False) == changed.decode()
    with pytest.raises(ValueError, match="not a skew-Hadamard matrix"):
        skew.stored_text(bad)


def test_skew_array_matches_the_pictured_layout(board, states):
    import numpy as np

    import skew

    display_rows = site_build().display_rows
    for order in (12, 52, 356):
        rows, _ = display_rows(board[1][skew.chosen_entries(states)[order]])
        assert np.array_equal(np.array(skew.gs_array(rows)), gs_array(rows))


def test_skew_check_rejects_a_matrix_that_is_not_skew_hadamard():
    import skew

    good = skew.gs_array([[1], [1], [1], [1]])
    skew.check_skew_hadamard(good)
    assert skew.matrix_text(good) == "++++\n-+-+\n-++-\n--++\n"
    symmetric = [[1, 1], [1, -1]]
    flipped = [list(row) for row in good]
    flipped[1][2], flipped[2][1] = 1, -1
    for bad in (symmetric, flipped, [[1, 0], [0, 1]], [[1, 1, 1]], []):
        with pytest.raises(ValueError):
            skew.check_skew_hadamard(bad)
    assert skew.check_skew_text("++++\n-+-+\n-++-\n--++\n") == 4
    for bad in ("++++\n-+-+\n-++-\n--++", "++\n+-\n", "+0\n0+\n", "+++\n", "", "\n"):
        with pytest.raises(ValueError):
            skew.check_skew_text(bad)


def test_every_written_matrix_is_skew_hadamard(board, data, states, tmp_path):
    """Every order that is not open has a file that is a skew-Hadamard matrix; an open order has none."""
    import hashlib

    import numpy as np

    import skew

    module = site_build()
    # The found matrices above the range are left out here: the build rebuilds and checks each, the tests
    # of their arrays rebuild them a second way, and one of them is written below.
    chosen = module.write_skew_matrices(tmp_path, states, board[1], above=False)
    assert chosen == skew.chosen_entries(states)
    is_open = set(data["types"]["skew-hadamard"]["open"])
    written = {int(p.stem.removeprefix("skew-")) for p in (tmp_path / "matrices").iterdir()}
    above = above_records(data)
    assert not written & set(above)
    # A matrix above the range is written from its record: the file while its text is at most 50 MB,
    # and above that the rows of the record.
    module.write_above_matrix(tmp_path, above[1416])
    text = (tmp_path / skew.file_name(1416)).read_bytes()
    assert hashlib.sha256(text).hexdigest() == above[1416]["sha256"] and text.count(b"\n") == 1416
    (tmp_path / skew.file_name(1416)).unlink()
    module.write_above_matrix(tmp_path, above[7496], quick=True)
    assert not (tmp_path / skew.file_name(7496)).exists()
    assert (tmp_path / skew.rows_file_name(7496)).read_text().split() == above[7496]["rows"]
    (tmp_path / skew.rows_file_name(7496)).unlink()
    assert {o for o in above if skew.has_download(o)} == {1416, 1712, 2360, 2696, 3352, 3880, 5336, 5392}
    assert skew.has_download(7070) and not skew.has_download(7072) and skew.rebuilt_in_build(7496)
    with pytest.raises(ValueError, match="does not match its sha256"):
        module.write_above_matrix(tmp_path, above[1416] | {"sha256": "0" * 64}, quick=True)
    assert written == set(orders.in_range(data)) - is_open and len(written) == 300 - len(is_open)
    assert {356, 476, 712, 952, 996, 1200} <= written and not {404, 428, 668} & written
    for order in sorted(written):
        lines = (tmp_path / skew.file_name(order)).read_text().splitlines()
        assert len(lines) == order and all(len(x) == order and set(x) <= {"+", "-"} for x in lines)
        # Entries are 1 and -1 and the order is at most 1200, so the float64 products are exact integers.
        h = np.array([[1.0 if c == "+" else -1.0 for c in line] for line in lines])
        assert np.array_equal(h + h.T, 2 * np.eye(order)), order
        assert np.array_equal(h @ h.T, order * np.eye(order)), order
        if order in chosen:
            # The file is the array of the chosen entry's rows with a skew block first.
            rows, pattern = module.display_rows(board[1][chosen[order]])
            assert pattern[0] == "k" and np.array_equal(h, gs_array(rows)), order
        else:
            assert states[order]["skew-hadamard"]["state"] == "verified"


def test_order_pages_cover_the_rows_without_a_board_cell(board, data, states, tmp_path, pages):
    import skew

    tmp_path = pages
    written = {int(p.stem.removeprefix("skew-")) for p in (tmp_path / "orders").iterdir()}
    above = set(BORDERED) | set(CLASSES) | {3352, 5392} | set(PRODUCTS) | set(QUATERNARY)
    assert written == {4 * n for n in range(2, 301, 2)} | above and len(written) == 150 + len(above)
    is_open = set(data["types"]["skew-hadamard"]["open"])
    for order in sorted(written):
        page = (tmp_path / f"orders/skew-{order}.html").read_text()
        assert f"<h1>Skew-Hadamard matrix of order {order}</h1>" in page and "<h2>References</h2>" in page
        if order in above:
            # The description for search engines names a matrix file only where the site offers one.
            what = "factors" if order in PRODUCTS else "rows"
            held = (
                "the site holds a matrix file that the build checks exactly"
                if skew.has_download(order)
                else f"the site holds the {what} that determine the matrix, and the build checks them exactly"
            )
            assert f'content="Skew-Hadamard matrix of order {order}: {held}."' in page
            assert (f'href="../matrices/skew-{order}.txt"' in page) == skew.has_download(order)
        offered = order not in is_open and skew.has_download(order)
        assert (f'href="../matrices/skew-{order}.txt" download' in page) == offered, order
        # A product offers its three factors in place of the rows.
        rows = not skew.has_download(order) and order not in PRODUCTS
        assert (f'href="../matrices/skew-{order}-rows.txt" download' in page) == rows, order
        assert (f'href="../matrices/skew-{order}-h.txt" download' in page) == (order in PRODUCTS), order
        assert 'href="../style.css"' in page and "—" not in page
    # The pages of the covered rows are the board cells, which carry the same block.
    module = site_build()
    d, r, b = board
    n = open_skew_row(board, states)
    cell = next(c for c in summary(d, r, b)["cells"] if (c["n"], c["stratum"]) == (n, "skew-sds"))
    block, _ = skew.matrix_block(data, 4 * n, states[4 * n]["skew-hadamard"], module.STORED, {}, Bibliography())
    assert block in module.cell_page(cell, d, r, block) and f"Matrix of order {4 * n}" in block
    assert "Matrix of order" not in module.cell_page(cell, d, r)


def test_pages_of_orders_above_the_range_describe_the_bordered_array(board, data, states, tmp_path, pages):
    from test_site import SLUGS, visible

    import skew

    tmp_path = pages
    records = bordered_records(data)
    for order, (moduli, _, size, orbits) in BORDERED.items():
        page = (tmp_path / f"orders/skew-{order}.html").read_text()
        text = visible(page)
        w = order // 4 - 1
        assert f"<h1>Skew-Hadamard matrix of order {order}</h1>" in page
        assert f"Order {order} is above the range of the board, which has a row for every order up to 1200" in text
        assert "needs odd n" not in text and '<span class="tag">verified</span>' in page
        assert f"Construction: Wallis–Whiteman bordered array, group of order {w}, Z_" in text
        assert f"found on {records[order]['date']}" in text and "with a computer search" in text
        assert "not a Goethals–Seidel quadruple, and the order is above the board's range" in text
        assert f"The matrix H of order {order} = 4({w} + 1) is the block matrix" in text
        assert "  1  −1  −1  −1  −e  −e  −e  −e\n" in page and " eᵀ  eᵀ  eᵀ −eᵀ −Bᵀ  Aᵀ  −D   C\n" in page
        assert "A, B and D be the type 1 matrices of the first, second and fourth rows" in text
        assert "C be the type 2 matrix of the third" in text
        assert f"each subset have {(w - 1) // 2} elements" in text and f"in {w - 3} ways" in text
        assert "it is −1 times the matrix printed in" in text and "state as a theorem" in text
        assert "every row has sum 1" in text and "add to −4 at every nonzero s" in text
        assert f"which has order {size}" in text and f"It has {orbits} orbits besides {{0}}." in text
        assert all(line in page for line in records[order]["rows"])
        assert "The repository holds the four rows and the sha256 of the matrix file, not the file" in text
        assert "The result has not been reviewed." in text and "does not claim priority" in text
        day = SEARCHED.get(order, "2026-11-26" if order > 9000 else "2026-11-25")
        assert f"on {day} found no earlier skew-Hadamard matrix of order {order}" in text
        assert (f'href="../matrices/skew-{order}.txt" download' in page) == skew.has_download(order)
        assert "<h2>References</h2>" in page
        if not skew.has_download(order):
            megabytes = round(order * (order + 1) / 1e6, 1)
            assert f"The matrix file would be {megabytes} MB of text, so the site does not offer it." in text
            assert f'href="../matrices/skew-{order}-rows.txt" download>Download the rows</a>' in page
            assert f"The sha256 of that text is {records[order]['sha256']}" in text
            assert "Download the matrix" not in text
        for key in ("wallis1972some", "momihara2019constructions", "cati2024database", "kishan2026skew"):
            assert f'href="../references.html#ref-{key}"' in page, key
        # The survey was among the sources read for the first four orders.
        assert ('href="../references.html#ref-egan2026recent"' in page) == (order < 2696 or order == 5336)
        # Plain language: no schema value, no marker left unresolved, no priority wording.
        assert not re.search(SLUGS, text), re.search(SLUGS, text).group(0)
        assert "—" not in text and "[@" not in text and "to our knowledge" not in text
        assert "first skew" not in text.lower() and "new record" not in text.lower()
        if len(moduli) == 1:
            assert f"G is the group of the integers modulo {w} under addition" in text
            assert "They are the circulant and the back-circulant matrix of x." in text
            assert "not circulant" not in text
        else:
            m1, m2 = moduli
            assert f"Here G is the group Z {m1} × Z {m2} :" in text
            assert f"Since {m1} and {m2} have no common factor, G is a cyclic group of order {w}" in text
            assert "they are not circulant matrices" in text
            assert f"consists of {m1} × {m1} blocks of order {m2}, each of them circulant" in text
    page = visible((tmp_path / "orders/skew-1712.html").read_text())
    assert "(4x 1 , 12x 2 ) of G, which has order 15 and takes k(1, 1) to 256k(1, 1)" in page
    assert 256 % 7 == 4 and 256 % 61 == 12
    assert "which gives t = 10 for m = 107, while 1712 = 2⁴ × 107" in page
    page = visible((tmp_path / "orders/skew-1416.html").read_text())
    assert "the map z ↦ 231z of G, which has order 11. It has 32 orbits besides {0}." in page
    # The page of a grid order keeps its own sentence.
    assert "a skew circulant block needs odd n" in (tmp_path / "orders/skew-808.html").read_text()


def test_page_of_order_9608_says_where_its_rows_come_from(data, pages):
    from test_site import SLUGS, visible

    import skew

    x = class_records(data)[9608]
    page = (pages / "orders/skew-9608.html").read_text()
    seen = visible(page)
    assert "Construction: Wallis–Whiteman bordered array, group of order 2401, Z_7 × Z_7 × Z_7 × Z_7" in seen
    assert "built by Michel de Messieres from published constructions and reported on 2026-12-26 in" in seen
    assert "with a computer search" not in seen and "the report describes no search for them" in seen
    assert "It credits the result to Primus from Transformer Lab (lab.cloud)." in seen
    assert "G is the additive group of the field F of 2401 elements" in seen
    assert "multiplied modulo x⁴ + 6x³ + 6x² + 5" in seen and "(0, 0, 0, 0), (0, 0, 0, 1), …, (6, 6, 6, 6)" in seen
    assert "e + s leaves a remainder below 16 on division by 32" in seen
    assert f"The shifts of the four rows are {skew.listing([0, 4, 8, 12])}." in seen
    assert "constant on the 32 classes of nonzero elements by the remainder of e, which have 75 elements each" in seen
    assert "gives four rows of this kind on the field of 49 elements, with 16 classes" in seen
    assert "up to the order of the rows, the signs of whole rows away from 0, and a change of variable" in seen
    assert "the map z ↦ 2z of G, which has order 3. It has 800 orbits besides {0}." in seen
    assert len(skew.multiplier_orbits(x["group"], x["multiplier"]["generator"])) == 801
    assert "The matrix H of order 9608 = 4(2401 + 1) is the block matrix" in seen
    # In this order of the elements the type 1 matrix is not circulant: its second row is not the first moved on.
    first, second = (skew.type_one(x["rows"][0], x["group"])[i] for i in (0, 1))
    assert "G is not a cyclic group, and in this order of its elements they are not circulant matrices." in seen
    assert second != first[-1] + first[:-1]
    assert all(line in page for line in x["rows"]) and "It does not rebuild the matrix" in seen
    assert f"The sha256 of that text is {x['sha256']}" in seen and "Download the matrix" not in seen
    # The arithmetic of the note.
    prime = lambda n: n > 1 and all(n % d for d in range(2, int(n**0.5) + 1))  # noqa: E731
    assert "gives t = 5 for v = 1201" in seen and prime(1201) and prime(2**5 * 1201 - 1) and 2**5 * 1201 == 38432
    assert 4803 == 3 * 1601 == 9608 // 2 - 1 and all(q % 16 != 9 for q in (7, 49, 2401))
    assert "claims no priority for n ≥ 2" in seen and "This reports the search and does not claim priority." in seen
    assert "The result has not been reviewed." in seen and "the report claims no new one" in seen
    for key in (*x["sources"], x["report"], "djokovic2026skew", "verma2026skew", "kishan2026skew"):
        assert f'href="../references.html#ref-{key}"' in page, key
    assert not re.search(SLUGS, seen), re.search(SLUGS, seen).group(0)
    assert "—" not in seen and "[@" not in seen and "to our knowledge" not in seen


def test_notes_give_what_two_more_tables_list_for_each_odd_part(data, pages):
    """The tables of koukouvinos2008skew (odd m below 500) and seberry2020hadamard (odd q up to 999), as read.

    Each value is the least t with a skew-Hadamard matrix of order 2^t m known, None where the table marks
    the odd part as having none, and no entry where the table does not reach it.
    """
    from test_site import visible

    first = {89: 4, 101: 10, 107: 10, 177: 12, 295: 5, 337: 18, 419: 4}
    second = {89: 4, 101: 10, 107: None, 177: None, 295: 5, 337: 18, 419: 4, 667: 6, 937: 5}
    found = {808: 101, 856: 107, 1416: 177, 1712: 107, 2360: 295, 2696: 337, 3352: 419, 5336: 667, 5392: 337, 7496: 937}
    stored = orders.validate_matrices(orders.load_matrices(), data, Bibliography())
    for order, odd in found.items():
        t = (order // odd).bit_length() - 1
        assert order == 2**t * odd and odd % 2 == 1 and odd < 1000
        # The order on the board is below what either table lists for its odd part.
        assert odd not in first or first[odd] > t
        assert second[odd] is None or second[odd] > t
        note = stored[order]["note"]
        assert "[@koukouvinos2008skew]" in note and "[@seberry2020hadamard]" in note
        page = (pages / f"orders/skew-{order}.html").read_text()
        seen = visible(page)
        if odd in first:
            assert f"for odd m below 500, gives t = {first[odd]} for m = {odd}" in seen
        else:
            assert f"for odd m below 500, stops below m = {odd}" in seen
        if second[odd] is None:
            assert f"for odd q up to 999, marks q = {odd} as having no such order known for any t" in seen
        else:
            assert f"for odd q up to 999, gives t = {second[odd]} for q = {odd}" in seen
        assert f"Neither has a skew-Hadamard matrix of order {order} = 2" in seen
        assert "Other tables of skew-Hadamard orders in books were not read." in seen
        assert 'ref-koukouvinos2008skew"' in page and 'ref-seberry2020hadamard"' in page
    # Order 356 is a board entry: its contribution carries the sentence, and both tables give 2^4 x 89.
    groups = {
        g["id"]: g for g in read_json(ROOT / "baselines/contributions.json", max_bytes=4 * 1024 * 1024)["contributions"]
    }
    text = groups["skew-pool-join-89"]["summary"]
    assert "both give t = 4 for 89, which is order 1424, and neither has order 356" in text
    assert (first[89], second[89], 2**4 * 89, 2**2 * 89) == (4, 4, 1424, 356)
    # The book's table of symmetric orders reaches 399 and marks 247, 259 and 267 as having none known.
    for v in (247, 259, 267):
        assert f"marks q = {v} as having none known" in groups[f"symmetric-twisted-{v}"]["summary"]


def test_pages_credit_earlier_uses_of_the_method(board, data, pages):
    """Each found order's page says where the parts of its method were used before, with a citation for each."""
    from test_site import visible

    import skew

    stored = orders.validate_matrices(orders.load_matrices(), data, Bibliography())
    found = {order: x for order, x in stored.items() if x["origin"] == "found"}
    assert len(found) >= 24
    spin = "three of them carried round by a multiplier, were used before in the Goethals–Seidel array"
    pair = "two pairs each carried by a multiplier, are described for the Goethals–Seidel array"
    same = "The same bordered array, with rows constant on classes of powers in a field of a prime number of elements"
    for order, x in found.items():
        page = (pages / f"orders/skew-{order}.html").read_text()
        seen = visible(page)
        cited = lambda key, page=page: f'ref-{key}"' in page  # noqa: E731
        # Rows constant on the orbits of multipliers: a standard method, cited once on every page of a search.
        searched = "classes" not in x
        assert seen.count("is a standard way to search for such rows") == searched
        assert cited("djokovic1992construction") == cited("djokovic2014some") == searched
        # A tie of three rows is the spin structure of an earlier paper, and two tied pairs the pair-spin
        # structure of a repository's notes, both for the array without a border.
        lengths = sorted(len(c) for c in x["tie"]["chains"]) if "tie" in x else []
        assert (spin in seen) == (lengths == [3]) == cited("djokovic2024two")
        assert (pair in seen) == (lengths == [2, 2]) == cited("kishan2026pairspin")
        assert ("here the relation is used in the bordered array" in seen) == bool(lengths)
        assert skew.tie_source(x) == {(): None, (3,): "djokovic2024two", (2, 2): "kishan2026pairspin"}[tuple(lengths)]
        # The bordered array was used with rows on classes of powers before: every bordered page cites that release,
        # in its note or in this sentence.
        if x["array"] == "bordered":
            assert cited("kline2026skew") and (same in seen) == ("[@kline2026skew]" not in x["note"])
        else:
            assert same not in seen
        # Matching through a hash, where the search did that.
        assert ("credits" in x) == ("hash" in x["search"])
        assert ("was used for searches of this kind in" in seen) == ("credits" in x)
        staged = "The join in stages on chosen values" in seen
        assert staged == (order in (856, 3352, 5392)) == cited("kishan2026method")
        assert "first" not in x.get("credits", "") and "priority" not in x.get("credits", "")
    assert sorted(o for o, x in found.items() if "tie" in x and len(x["tie"]["chains"]) == 2) == [2696, 10376]
    assert "the choice of rows whose autocorrelations lie near their mean" in found[856]["credits"]
    # Other shapes of tie have no earlier work named.
    assert skew.tie_source({"tie": {"chains": [[1, 2, 3, 4]]}}) is None and skew.tie_source({}) is None


def test_amicable_pairs_of_the_paley_fields():
    """The pair of order q + 1 passes its exact check for prime and prime-power q; a bad field is refused."""
    import numpy as np

    import skew

    for field in ({"p": 3, "modulus": [0, 1]}, {"p": 7, "modulus": [0, 1]}, {"p": 3, "modulus": [1, 2, 0, 1]}):
        m, n = skew.amicable_pair(field)
        skew.check_amicable(m, n)
        a, b = (np.array([[1 if c == "+" else -1 for c in line] for line in x]) for x in (m, n))
        order = len(m)
        assert np.array_equal(a + a.T, 2 * np.eye(order, dtype=int)) and np.array_equal(b, b.T)
        assert np.array_equal(b @ b.T, order * np.eye(order, dtype=int)) and np.array_equal(a @ b.T, b @ a.T)
    for field, words in (
        ({"p": 5, "modulus": [0, 1]}, "not congruent to 3 modulo 4"),
        ({"p": 9, "modulus": [0, 1]}, "is not a prime"),
        ({"p": 3, "modulus": [2, 1, 0, 1]}, "not irreducible"),
        ({"p": 3, "modulus": [1, 2, 0, 2]}, "not a monic polynomial"),
    ):
        with pytest.raises(ValueError, match=words):
            skew.amicable_pair(field)
    # The block R + RS that the source prints in place of US - U does not give a Hadamard matrix.
    m, n = skew.amicable_pair({"p": 7, "modulus": [0, 1]})
    # In the integers modulo 7, U has its ones at b = -a, where US - U is -1 and R + RS is 1.
    printed = [n[0]] + [
        "".join("+" if j == 1 + (-a % 7) else c for j, c in enumerate(line)) for a, line in enumerate(n[1:])
    ]
    assert all(line[1 + (-a % 7)] == "-" for a, line in enumerate(n[1:]))
    with pytest.raises(ValueError, match="do not give N N"):
        skew.check_amicable(m, printed)


def test_product_is_the_kronecker_identity_and_is_checked():
    """K = I ⊗ M + T ⊗ N from a skew-Hadamard matrix of order 8 and the pair of order 12, 28 or 4."""
    import hashlib

    import numpy as np

    import skew

    outer_m, _ = skew.amicable_pair({"p": 7, "modulus": [0, 1]})
    outer = "".join(line + "\n" for line in outer_m)
    for p, modulus in ((11, [0, 1]), (3, [1, 2, 0, 1]), (3, [0, 1])):
        q = p ** (len(modulus) - 1)
        record = {
            "order": 8 * (q + 1),
            "parameters": {"from_order": 8, "amicable_order": q + 1, "q": q},
            "field": {"p": p, "modulus": modulus},
        }
        m, n = skew.product_factors(record, outer)
        text = skew.product_text(outer, m, n)
        assert skew.check_skew_text(text) == 8 * (q + 1)
        h, a, b = (np.array([[1 if c == "+" else -1 for c in line] for line in x]) for x in (outer_m, m, n))
        k = np.kron(np.eye(8, dtype=int), a) + np.kron(h - np.eye(8, dtype=int), b)
        assert skew.matrix_text(k.tolist()) == text and len(hashlib.sha256(text.encode()).hexdigest()) == 64
    for change, words in (
        ({"order": 8 * 13}, "do not agree"),
        ({"parameters": {"from_order": 12, "amicable_order": 12, "q": 11}}, "do not agree"),
        ({"field": {"p": 7, "modulus": [0, 1]}}, "do not agree"),
    ):
        with pytest.raises(ValueError, match=words):
            skew.product_factors(record | change, outer)
    with pytest.raises(ValueError, match="outer factor is not a skew-Hadamard matrix"):
        skew.product_factors(record, outer.replace("+", "-", 1))


# The stored products: the outer order, the board entry of the outer factor if any, and the field.
PRODUCTS = {
    15664: (356, "n89-355e2d80dd11b3ac970c", {"p": 43, "modulus": [0, 1]}),
    23968: (856, None, {"p": 3, "modulus": [1, 2, 0, 1]}),
}


def product_records(data):
    stored = orders.validate_matrices(orders.load_matrices(), data, Bibliography())
    found = {order: x for order, x in stored.items() if x["origin"] == "product"}
    assert sorted(found) == sorted(PRODUCTS)
    return found


def test_products_have_checked_factors_and_pages(board, data, pages):
    """Each product names its factors, which pass their exact checks, and its page states the construction."""
    from test_site import visible

    import skew

    for order, x in product_records(data).items():
        h, entry, field = PRODUCTS[order]
        q = field["p"] ** (len(field["modulus"]) - 1)
        assert (x.get("entry"), x["field"], x["parameters"]) == (
            entry,
            field,
            {"from_order": h, "amicable_order": q + 1, "q": q},
        )
        assert order == h * (q + 1) and order > 8000 and not skew.has_download(order)
        outer = site_build().product_outer(x, board[1])
        m, n = skew.product_factors(x, outer)
        assert len(m) == len(n) == q + 1 and outer.count("\n") == h
        seen = visible((pages / f"orders/skew-{order}.html").read_text())
        assert f"The matrix of order {order} = {h} × {q + 1} is K = I ⊗ M + T ⊗ N" in seen
        assert "the block US − U makes N a Hadamard matrix" in seen and "It does not rebuild K" in seen
        assert "does not claim priority" in seen and "The result has not been reviewed." in seen
        page = (pages / f"orders/skew-{order}.html").read_text()
        for key in ("wallis1970configurations", "williamson1944hadamard", "wallis1971amicable", "cati2024database"):
            assert f'href="../references.html#ref-{key}"' in page, key
        for name in "HMN":
            assert f'href="../{skew.factor_file_name(order, name)}"' in page
    with pytest.raises(ValueError, match="not a board quadruple"):
        site_build().product_outer(product_records(data)[15664] | {"entry": "n91-missing"}, board[1])


@pytest.mark.slow
@pytest.mark.parametrize("order", sorted(PRODUCTS))
def test_product_is_rebuilt_and_checked_exactly(board, data, order):
    """The build checks the factors only at these orders; this rebuilds K, compares the sha256 and checks it."""
    import hashlib

    import skew

    x = product_records(data)[order]
    outer = site_build().product_outer(x, board[1])
    text = skew.product_text(outer, *skew.product_factors(x, outer))
    assert hashlib.sha256(text.encode()).hexdigest() == x["sha256"]
    assert skew.check_skew_text(text) == order


def quaternary_records(data):
    found = {order: x for order, x in above_records(data).items() if x["array"] == "quaternary"}
    assert sorted(found) == sorted(QUATERNARY)
    return found


def test_kline_records_give_the_matrices_of_the_deposit(data):
    """Each record's rows and q give the matrix file of its order in the deposit, whose sha256 it records.

    The rows of length up to 300 are the rows of the board entry of that length, and the build rebuilds the
    matrices up to order 8000 here; the tests marked slow rebuild the others.
    """
    import skew

    for order, x in quaternary_records(data).items():
        t, q, digest = QUATERNARY[order]
        assert x["sha256"] == digest and x["parameters"] == {"conference_order": 2 * t, "q": q}
        assert order == 2 * t * (q + 1) and x["construction"] == "Kline's construction" and "file" not in x
        assert tuple(x["sources"]) == orders.QUATERNARY_SOURCES and x["deposit"] == "demessieres2026skew"
        assert x["date"] == "2026-12-20"
        assert x["contributors"] == [{"name": "Michel de Messieres", "github": "MicheldeMessieres"}]
        rows = skew.quaternary_rows(x)
        assert x["row_sums"][:2] == [1, 1] and sum(s * s for s in x["row_sums"]) == 4 * t
        if t in QUATERNARY_ENTRIES:
            entry = read_json(ROOT / f"quadruples/{QUATERNARY_ENTRIES[t]}.json")
            assert entry["n"] == t and [[1 if c == "+" else -1 for c in line] for line in rows] == entry["rows"]
        else:
            assert t > BOARD_MAX_N
        if skew.rebuilt_in_build(order):
            assert skew.stored_text(x, check=False).count("\n") == order
    # The five orders below 10,000 have the census entry in their Before cell, the six above have none.
    before = site_build().NEW_RESULT_BEFORE
    assert [before["Skew-Hadamard", o] for o in sorted(QUATERNARY) if o < 10000] == [
        "smallest known: 2⁴ × 485",
        "smallest known: 2⁴ × 927",
        "smallest known: 2¹⁶ × 1067",
        "smallest known: 2²² × 1205",
        "smallest known: 2²⁷ × 1243",
    ]
    assert {before["Skew-Hadamard", o] for o in QUATERNARY if o > 10000} == {"no table covers this order"}


def test_kline_construction_gives_skew_hadamard_matrices_at_lengths_3_and_5():
    """Every quadruple of length 3 or 5 with two rows of skew type gives skew-Hadamard matrices for q = 3, 7, 11.

    The quadruples are all rows a, b of skew type and c, d whose periodic autocorrelations add to zero at
    every nonzero shift. Each conference matrix passes its exact check, and each matrix the exact check of
    the build.
    """
    import itertools

    import skew

    def paf(row):
        x = [1 if c == "+" else -1 for c in row]
        return tuple(sum(x[j] * x[(j + s) % len(x)] for j in range(len(x))) for s in range(1, len(x)))

    for t in (3, 5):
        half = (t - 1) // 2
        skew_rows = [
            "+" + "".join(h) + "".join(reversed("".join(h).translate(skew.SWAP)))
            for h in itertools.product("+-", repeat=half)
        ]
        any_rows = ["".join(x) for x in itertools.product("+-", repeat=t)]
        quadruples = [
            (a, b, c, d)
            for a, b, c, d in itertools.product(skew_rows, skew_rows, any_rows, any_rows)
            if not any(map(sum, zip(paf(a), paf(b), paf(c), paf(d), strict=True)))
        ]
        assert quadruples, t
        for rows in quadruples:
            skew.check_conference(rows)
            for q in (3, 7, 11):
                assert skew.check_skew_text(skew.quaternary_text(rows, q)) == 2 * t * (q + 1)


def test_paley_matrices_are_a_ra_and_cra_on_the_projective_line():
    """A, S and T are Paley's matrix A, RA and CRA, as the census states them.

    The points of the projective line are the vectors (x, 1) and (1, 0), in this order. A has 1 on the
    diagonal and the character of the determinant of the two points elsewhere. A matrix g of order 2 acts by
    the signed permutation matrix with the character of l in row p' and column p, where g p = l p'; R is the
    one of g = (1, 0; 0, -1) and C the one of g = (0, -1; 1, 0). A single changed sign fails the check.
    """
    import numpy as np

    import skew

    for q in (3, 7, 11, 19, 23, 43, 199):

        def chi(x, q=q):
            return 0 if x % q == 0 else (1 if pow(x, (q - 1) // 2, q) == 1 else -1)

        points = [(x, 1) for x in range(q)] + [(1, 0)]

        def signed(g, q=q, points=points):
            m = np.zeros((q + 1, q + 1), dtype=int)
            for k, (x, y) in enumerate(points):
                u, w = (g[0] * x + g[1] * y) % q, (g[2] * x + g[3] * y) % q
                scale, image = (w, (u * pow(w, -1, q) % q, 1)) if w else (u, (1, 0))
                m[points.index(image), k] = chi(scale)
            return m

        a = np.array([[1 if u == v else chi(u[0] * v[1] - u[1] * v[0]) for v in points] for u in points])
        r, c = signed((1, 0, 0, -1)), signed((0, -1, 1, 0))
        got = [np.array([[1 if ch == "+" else -1 for ch in line] for line in x]) for x in skew.paley_matrices(q)]
        assert all(np.array_equal(x, y) for x, y in zip(got, (a, r @ a, c @ r @ a), strict=True)), q
    a, s, t = ([[1 if ch == "+" else -1 for ch in line] for line in x] for x in skew.paley_matrices(7))
    flipped = [row[:] for row in t]
    flipped[1][2] = flipped[2][1] = -t[1][2]
    for bad in ((a, s, s), (a, s, flipped), (s, s, t), (a, a, t)):
        with pytest.raises(ValueError):
            skew.check_paley(*bad)
    for q in (13, 15, 17, 2):
        with pytest.raises(ValueError, match="not a prime congruent to 3 modulo 4"):
            skew.paley_matrices(q)


def test_kline_checks_reject_a_changed_record(data):
    """A changed row, multiplier, sum or parameter fails the exact checks of the build."""
    import skew

    x = quaternary_records(data)[3880]
    assert skew.quaternary_rows(copy.deepcopy(x)) == x["rows"]

    def flip(line, j):
        return line[:j] + line[j].translate(skew.SWAP) + line[j + 1 :]

    def rows(k, j):
        return lambda y: y["rows"].__setitem__(k, flip(y["rows"][k], j))

    def sums(k, j):
        def change(y):
            rows(k, j)(y)
            y["row_sums"][k] = sum(1 if c == "+" else -1 for c in y["rows"][k])

        return change

    for change, match in (
        (rows(0, 1), "not of skew type"),
        (rows(2, 0), "row sums"),
        (sums(3, 0), "autocorrelations"),
        (lambda y: y["multiplier"].update(generator=2), "does not have order 3"),
        (lambda y: y["multiplier"].update(generator=96, order=2), "not fixed by the multiplier 96"),
        (lambda y: y["parameters"].update(q=23), "do not agree"),
        (lambda y: y["parameters"].update(q=17), "not a prime congruent to 3 modulo 4"),
        (lambda y: y["parameters"].update(conference_order=196), "do not agree"),
        (lambda y: y["rows"].pop(), "four rows"),
    ):
        y = copy.deepcopy(x)
        change(y)
        with pytest.raises(ValueError, match=match):
            skew.quaternary_rows(y)
    # The conference matrix of rows that fail a condition fails its own check.
    with pytest.raises(ValueError, match="not orthogonal"):
        skew.check_conference((*x["rows"][:2], flip(x["rows"][2], 0), x["rows"][3]))
    with pytest.raises(ValueError, match="not skew-symmetric"):
        skew.check_conference((flip(x["rows"][0], 1), *x["rows"][1:]))
    assert pow(96, 2, 97) == 1 and pow(35, 3, 97) == 1


def test_pages_of_kline_orders_state_the_construction_and_the_checks(data, pages):
    from test_site import SLUGS, visible

    import skew

    for order, x in quaternary_records(data).items():
        t, q, digest = QUATERNARY[order]
        page = (pages / f"orders/skew-{order}.html").read_text()
        text = visible(page)
        assert f"Construction: Kline's construction, quaternary conference matrix of order {2 * t}, q = {q} " in text
        assert "The four rows were found by Michel de Messieres with a computer search" in text
        assert "the matrix was published on 2026-12-20 in the deposit" in text
        assert f"built from a Goethals–Seidel quadruple of length {t} by the construction of Kline" in text
        assert (
            "The construction is stated in the census" in text and "None of the three has been peer reviewed." in text
        )
        assert f"Let t = {t}, and read each of the four rows" in text and f"Let q = {q}, a prime" in text
        assert all(line in page for line in x["rows"])
        assert f"The row sums are {skew.listing(x['row_sums'])}, and their squares add to 4t = {4 * t}." in text
        assert f"The matrix U of order 2t = {2 * t} is made of four blocks of order t" in text
        assert "These are the matrices A, RA and CRA of the census" in text
        assert f"The matrix H of order {order} = 2t(q + 1) is I ⊗ A + U 1 ⊗ S + U 2 ⊗ T" in text
        assert f"= {order}I." in text and "H + H T = 2I" in text
        assert f"checks U T = −U, UU * = {2 * t - 1}I and the stated properties of A, S and T exactly" in text
        assert ("It does not rebuild H" in text) == (not skew.rebuilt_in_build(order))
        assert ("It then rebuilds H, compares the sha256" in text) == skew.rebuilt_in_build(order)
        assert "The result has not been reviewed." in text and "Primus" in text
        assert ("does not claim priority" in text) == (order < 10000)
        assert ("does not claim that the order was open" in text) == (order > 10000)
        assert (f'href="../matrices/skew-{order}.txt" download' in page) == skew.has_download(order)
        if not skew.has_download(order):
            assert f"The sha256 of that text is {digest}" in text
        for key in ("kline2026real", "kline2026odd", "djokovic2026skew", "demessieres2026skew", "djokovic2014some"):
            assert f'href="../references.html#ref-{key}"' in page, key
        assert not re.search(SLUGS, text), re.search(SLUGS, text).group(0)
        assert "—" not in text and "[@" not in text and "to our knowledge" not in text
        assert "first skew" not in text.lower() and "new record" not in text.lower()


@pytest.mark.slow
@pytest.mark.parametrize("order", sorted(o for o in QUATERNARY if o > 8000))
def test_kline_matrix_is_rebuilt_and_checked_exactly(data, order):
    """The build checks the rows and the factors only at these orders; this rebuilds H, compares the sha256 and
    checks it exactly."""
    import hashlib

    import skew

    text = skew.found_text(quaternary_records(data)[order])
    assert hashlib.sha256(text.encode()).hexdigest() == QUATERNARY[order][2]
    assert skew.check_skew_text(text) == order


def prime_power(q):
    """Whether q is a power of a prime."""
    p = next((p for p in range(2, q + 1) if q % p == 0), None)
    while p and q % p == 0:
        q //= p
    return p is not None and q == 1


def quaternary_products(limit):
    """Twice the products, up to limit, of the orders of symmetric quaternary Hadamard matrices in verma2026skew.

    Those orders are q + 1 for a prime power q = 1 mod 4 and (q + 1) / 2 for a prime power q = 3 mod 4.
    """
    powers = [q for q in range(3, 2 * limit) if q % 2 and prime_power(q)]
    factors = sorted({q + 1 if q % 4 == 1 else (q + 1) // 2 for q in powers})
    products, new = {1}, {1}
    while new:
        new = {a * d for a in new for d in factors if 2 * a * d <= limit} - products
        products |= new
    return {2 * a for a in products}


def test_open_symmetric_orders_are_reached_by_no_simple_construction(data, states):
    """The list of open orders is copied from one survey; constructions are applied to it here a second time."""
    t = data["types"][orders.SYMMETRIC]
    assert len(t["listed_open"]) == 21 and min(t["open"]) == 428
    assert set(t["listed_open"]) - set(t["open"]) == {952} == quaternary_products(1200) & set(t["listed_open"])
    settled = {o for o, s in states.items() if s[orders.SYMMETRIC]["state"] != "open"}
    for order in t["open"]:
        # Paley: q + 1 for q = 3 mod 4, and 2(q + 1) for q = 1 mod 4.
        assert not prime_power(order - 1)
        assert not (order % 8 == 4 and prime_power(order // 2 - 1))
        # Kronecker products of symmetric matrices, doubling among them.
        assert not any(order % a == 0 and (a == 2 or a in settled) for a in range(2, order) if order // a in settled)
        v = order // 4
        # 4q for q = 1 mod 8, and 4(q + 2) for q = 5 mod 8 with a skew-Hadamard matrix of order (q + 3) / 2.
        assert not (v % 8 == 1 and prime_power(v))
        skew_order = (v + 1) // 2
        reached = v % 8 == 7 and prime_power(v - 2) and states[skew_order]["skew-hadamard"]["state"] != "open"
        assert not reached, order


def test_symmetric_matrix_of_order_952():
    """The construction of verma2026skew for 952 = 2 x 14 x 34, with symmetric quaternary matrices a + ib."""
    import numpy as np

    def character(q):
        return np.array([0] + [1 if pow(x, q // 2, q) == 1 else -1 for x in range(1, q)])

    def of_order_q_plus_1(q):
        """C + iI, where C is the symmetric conference matrix of Paley for a prime q = 1 mod 4."""
        c = np.ones((q + 1, q + 1), dtype=int)
        c[1:, 1:] = character(q)[np.subtract.outer(range(q), range(q)) % q]
        c[0, 0] = 0
        return c, np.eye(q + 1, dtype=int)

    def of_order_half(q):
        """Order (q + 1) / 2 for a prime q = 3 mod 4: 0 and one of y, -1/y for every other y in the field index it.

        With s = X(1 - yz) + iX(y + z), where X is the quadratic character, the entry at y, z is s / (1 + i). Where
        a part of s is 0, the term iX(1 + yy)s is added to s first.
        """
        chi = character(q)
        y = np.array([x for x in range(q) if x == 0 or x < -pow(x, -1, q) % q])
        a, b, e = chi[(1 - np.outer(y, y)) % q], chi[np.add.outer(y, y) % q], chi[(1 + y * y) % q][:, None]
        a, b = np.where(a, a, -e * b), np.where(b, b, e * a)
        return (a + b) // 2, (b - a) // 2

    for q in (3, 7, 11, 19, 67):
        a, b = of_order_half(q)
        assert len(a) == (q + 1) // 2 and np.array_equal(a, a.T) and np.array_equal(b, b.T)
        assert (abs(a) + abs(b) == 1).all() and np.array_equal(b @ a.T, a @ b.T)
        assert np.array_equal(a @ a.T + b @ b.T, len(a) * np.eye(len(a)))
    (a, b), (c, d) = of_order_q_plus_1(13), of_order_half(67)
    h = np.kron(np.kron(a, c) - np.kron(b, d), [[1, 1], [1, -1]])
    h += np.kron(np.kron(a, d) + np.kron(b, c), [[1, -1], [-1, -1]])
    assert h.shape == (952, 952) and (abs(h) == 1).all()
    assert np.array_equal(h, h.T) and np.array_equal(h @ h.T, 952 * np.eye(952))


def test_symmetric_matrices_of_the_board(board, states):
    """The array of the chosen entry is a symmetric Hadamard matrix, checked here with numpy at some lengths."""
    import numpy as np

    display_rows = site_build().display_rows
    chosen = symmetric.chosen_entries(states)
    assert len(chosen) >= 87
    forms = {order // 4: symmetric.form(display_rows(board[1][ident])[0]) for order, ident in chosen.items()}
    assert {n for n, kind in forms.items() if kind == "twisted"} == {247, 259, 267}
    for n in (1, 2, 3, 8, 13, 37, 65, 124, 229, 259, 300):
        rows, _ = display_rows(board[1][chosen[4 * n]])
        if forms[n] == "propus":
            s, e, _, o = propus.shape(rows, symmetric.symmetric_rows(rows))
            h = np.array(propus.array(rows[s], rows[e], rows[o]), dtype=float)
        else:
            multiplier, w, y, _, z = twisted.shape(rows)
            h = np.array(twisted.array(rows[w], rows[y], rows[z], multiplier), dtype=float)
        assert h.shape == (4 * n, 4 * n) and set(np.unique(h)) <= {1.0, -1.0}
        assert np.array_equal(h, h.T) and np.array_equal(h @ h.T, 4 * n * np.eye(4 * n))
    # At n = 11 no row of a stored quadruple with two equal rows is symmetric about its first entry.
    assert states[44][orders.SYMMETRIC]["state"] == "known"


def test_symmetric_block_states_what_is_held_known_or_open(data, states):
    bib = Bibliography()

    def text(order, entry=None):
        return symmetric.block(data, order, states[order][orders.SYMMETRIC], entry, bib)

    held, keys = text(148, ("n37-934933247daf3a0af9d5", "propus"))
    assert held.startswith('<h2 id="symmetric">Symmetric Hadamard matrix of order 148</h2>') and ">on board<" in held
    assert 'href="../entries/n37-934933247daf3a0af9d5.html"' in held and "symmetric row and two equal rows" in held
    assert 'href="../matrices/propus-n37-934933247daf3a0af9d5.txt" download' in held
    assert "H H<sup>T</sup> = 148I exactly" in held
    assert keys == set(propus.ARRAY_SOURCES)
    tied, _ = text(988, ("n247-308b784a56a0a484fe03", "twisted"))
    assert 'href="../matrices/symmetric-n247-308b784a56a0a484fe03.txt" download' in tied and "multiplier" in tied
    with pytest.raises(ValueError, match="no entry was chosen"):
        text(148)
    known, keys = text(356)
    assert ">known<" in known and "a symmetric Hadamard matrix of this order is known" in known
    assert "download" not in known and keys == {"djokovic2026skew"}
    is_open, keys = text(428)
    assert ">open<" in is_open and "no symmetric Hadamard matrix of this order is known" in is_open
    assert "dated 2026-12-08" in is_open and keys == {"djokovic2026skew"}
    later, keys = text(952)
    assert ">known<" in later and "dated 2026-12-17, a symmetric Hadamard matrix of this order is known." in later
    assert "The order is open in" in later and "dated 2026-12-08." in later
    assert "The order is open in" not in known and keys == {"verma2026skew", "djokovic2026skew"}


def test_new_symmetric_order_carries_the_new_result_marker(states):
    marked = orders.grid_cells(247, states, new_symmetric={247}).split("<td")[3]
    assert 'data-type="symmetric-hadamard"' in marked and marked.count('class="participant"') == 1
    assert "new result of this board" in marked and 'data-origins="participant-result"' in marked
    plain = orders.grid_cells(65, states, new_symmetric={247}).split("<td")[3]
    assert 'class="participant"' not in plain and 'data-origins="published-import"' in plain
