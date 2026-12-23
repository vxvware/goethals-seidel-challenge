"""The page of class counts outside the grid, and the class lists it links.

The counts and lists are those of verify/other_counts.py, which checks every
listed quadruple on each build. The board has no cell for them: the grid
counts circulant quadruples whose rows are each symmetric or skew.
"""

import shutil
from collections.abc import Callable
from math import prod
from pathlib import Path

from orders import esc
from references import Bibliography
from verify import other_counts
from verify.common import JSONObject

PAGE = "other-counts.html"
FOLDER = "counts"
TITLE = "Counts outside the grid"
DESCRIPTION = (
    "Equivalence classes of Goethals–Seidel quadruples over the non-cyclic abelian groups of odd order below 63, "
    "and of circulant quadruples with blocks amicable in pairs for n up to 36."
)
REPOSITORY = "https://github.com/vxvware/goethals-seidel-challenge"
TYPE_LABELS = {"ssss": "Williamson (ssss)", "ksss": "good (ksss)", "kkss": "G-matrices (kkss)"}
# The one length of the second table that was not searched: a theorem and a published classification give its 0.
BY_THEOREM = 35


def source(path: str) -> str:
    return f'<a href="{REPOSITORY}/tree/main/{esc(path)}"><code>{esc(path)}</code></a>'


def group(factors: list[int]) -> str:
    return " × ".join(f"Z<sub>{m}</sub>" for m in factors)


def group_file(factors: list[int], pattern: str) -> str:
    return f"{other_counts.group_name(factors)}-{pattern}.txt"


def amicable_file(n: int) -> str:
    return f"not-symmetric-n{n}.txt"


def table(head: list[str], rows: list[list[str]]) -> str:
    cells = "".join(f'<th scope="col">{esc(name)}</th>' for name in head)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{cells}</tr></thead><tbody>{body}</tbody></table></div>'


def listed(count: int, name: str) -> str:
    """A count, linked to the text file with one quadruple of each class unless it is 0."""
    return f'<a href="{FOLDER}/{esc(name)}">{count:,}</a>' if count else "0"


def group_table(rows: list[JSONObject]) -> str:
    return table(
        ["group", "n", "order 4n", *TYPE_LABELS.values()],
        [
            [group(row["factors"]), str(n := prod(row["factors"])), str(4 * n)]
            + [listed(row[p], group_file(row["factors"], p)) for p in TYPE_LABELS]
            for row in rows
        ],
    )


def amicable_table(rows: list[JSONObject]) -> str:
    return table(
        ["n", "order 4n", "symmetric", "not symmetric", "total"],
        [
            [
                str(row["n"]),
                str(4 * row["n"]),
                f'<a href="cells/n{row["n"]}-williamson.html">{row["symmetric"]:,}</a>',
                listed(row["not_symmetric"], amicable_file(row["n"])),
                f"{row['symmetric'] + row['not_symmetric']:,}",
            ]
            for row in rows
        ],
    )


def page(data: JSONObject, bib: Bibliography) -> str:
    last = data["amicable"][-1]["n"]
    text = f"""<p>The grid counts quadruples of circulant blocks whose first rows are each symmetric or skew. This page counts two other kinds: blocks over an abelian group that is not cyclic, and circulant blocks that are amicable in pairs, whether or not their rows are symmetric.</p>
<h2>Blocks over a group that is not cyclic</h2>
<p>Let G be an abelian group of odd order n, written additively. A row is a function x from G to {{1, −1}} with x(0) = 1. It is symmetric if x(−g) = x(g) for every g in G, and skew if x(−g) = −x(g) for every g other than 0. The autocorrelation of x at g is the sum of x(h)x(g + h) over all h in G. Four rows form a quadruple if their autocorrelations add to 0 at every g other than 0, and the Goethals–Seidel array over G then gives a Hadamard matrix of order 4n [@djokovic2009supplementary]. The type of a quadruple lists its rows, k for a skew row and s for a symmetric one.</p>
<p>The table has every abelian group of odd order below {other_counts.GROUP_ORDER_LIMIT} that is not cyclic. It counts quadruples up to a reordering of the rows, the replacement of a row x(g) by x(−g), and an automorphism of G applied to all four rows. No quadruple over these groups has three skew rows: a skew row has sum 1 and the squares of the four row sums add to 4n, so the fourth sum would have square 4n − 3, and that is not a square for any n in the table.</p>
%GROUPS%
<p>A number other than 0 links to a text file with one quadruple of each class. The entries of a row follow the elements of G in lexicographic order.</p>
<p>For Z<sub>3</sub> × Z<sub>3</sub>, Z<sub>5</sub> × Z<sub>5</sub>, and Z<sub>3</sub> × Z<sub>3</sub> × Z<sub>3</sub>, an exhaustive search [@djokovic2009supplementary] had settled which types exist for each choice of row sums, and the counts agree with it. For Z<sub>7</sub> × Z<sub>7</sub> the same paper reports two inequivalent quadruples of type ssss, with every row sum 7 or −7, and leaves the other cases open. All 25 classes in the table have those row sums.</p>
<h2>Circulant blocks that are amicable in pairs</h2>
<p>Let A, B, C, and D be circulant matrices of order n with entries 1 and −1, and let I be the identity matrix. Williamson's array [@williamson1944hadamard] gives a Hadamard matrix of order 4n from them if AA<sup>T</sup> + BB<sup>T</sup> + CC<sup>T</sup> + DD<sup>T</sup> = 4nI and every two of the blocks are amicable, which means XY<sup>T</sup> = YX<sup>T</sup> for the blocks X and Y. Two symmetric circulant blocks are always amicable, and the Williamson column of the grid is about quadruples of symmetric blocks. The quadruples that satisfy the two conditions, symmetric or not, are called Williamson-type in [@bennett2026quaternionic], which lists them up to equivalence for n up to 21.</p>
<p>The table has the same classes for those n and continues to n = {last}, under the equivalence of that paper. The four first rows can be reordered, and any one of them can be negated or, for even n, shifted cyclically by n/2. All four together can be shifted cyclically, have their indices multiplied by a unit modulo n, or, for even n, have every second entry negated. A class is symmetric if it contains a quadruple of symmetric blocks.</p>
%AMICABLE%
<p>The symmetric counts are the published ones, from [@holzmann2008williamson] for odd n and [@bright2020williamson] for even n, and link to the board's quadruples. The grid can show a larger number at even n, because its equivalence includes neither the shift by n/2 nor the negation of every second entry. A count of classes that are not symmetric links to a text file with one quadruple of each.</p>
<p>Every quadruple is equivalent to one of symmetric blocks when n is an odd prime, and when n is the product of two odd primes each of which generates the units modulo the other. This is a theorem of [@fitzpatrick2023williamson], cited here as [@bennett2026quaternionic] states it. The 0 at n = {BY_THEOREM} follows from it, since no quadruple of symmetric blocks exists there [@holzmann2008williamson]. The other counts are from searches, and among odd n only n = 9 has a class that is not symmetric.</p>
<h2>Searches</h2>
%SEARCHES%"""  # noqa: E501
    searches = (
        "<p>Both tables were computed for this board in 2026 by exhaustive search, with the programs in %ABELIAN% and "
        "%AMICABLE_SOURCE%. Each count over a group was found by two methods: one solves for the last two rows, which "
        "are symmetric, from the first two by linear equations modulo 2, as in [@holzmann2008williamson], and the "
        "other joins pairs of rows on their autocorrelations. For amicable blocks, two programs gave the same "
        "classes at every n from 3 to 33. At 34 one program ran twice, on two machines and with the "
        "work divided differently, and at 36 it ran once.</p>"
        "<p>Every build of this site checks each listed quadruple against its definition, and the tests check that no "
        "two are equivalent. To repeat a row of either table from a clone of the repository:</p>"
        "<pre>uv run python tools/replay_other_counts.py group 5,5\n"
        "uv run python tools/replay_other_counts.py amicable 24</pre>"
    )
    text = bib_text(text.replace("%SEARCHES%", searches), bib)
    return (
        f'<article class="entry"><div class="eyebrow">equivalence classes</div><h1>{esc(TITLE)}</h1>'
        + text.replace("%GROUPS%", group_table(data["groups"]))
        .replace("%AMICABLE%", amicable_table(data["amicable"]))
        .replace("%ABELIAN%", source("research/starter/abelian"))
        .replace("%AMICABLE_SOURCE%", source("research/starter/amicable"))
        + '<p><a href="./#board">Back to the board</a></p></article>'
    )


def bib_text(text: str, bib: Bibliography) -> str:
    """Replace each [@key] marker of a text that is already HTML by its linked number."""
    for key in set(bib.keys_in(text)):
        text = text.replace(f"[@{key}]", bib.mark(key))
    return text


def write(out: Path, shell: Callable[..., str], bib: Bibliography) -> None:
    """Write the page and one text file for each nonzero count of the lists."""
    data = other_counts.load()
    folder = out / FOLDER
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir()
    files = {group_file(row["factors"], p): lines for row in data["groups"] for p, lines in row["lines"].items()}
    files |= {amicable_file(row["n"]): row["lines"] for row in data["amicable"]}
    for name, lines in files.items():
        if lines:
            (folder / name).write_text("".join(line + "\n" for line in lines))
    (out / PAGE).write_text(shell(TITLE, page(data, bib), description=DESCRIPTION))
