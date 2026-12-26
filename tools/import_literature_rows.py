"""Import published cyclic supplementary difference sets as quadruple entries.

The board records several orders as "published, not imported": a paper proves
existence but no verified rows are on the board. This tool holds a table of
such published sets, transcribed as index lists, converts each to four ±1 rows
with Djokovic's convention (x_i = -1 for i in the set, +1 otherwise, so a skew
set not containing 0 gives a skew row with x_0 = +1), verifies the rows with the
board's exact verifier, and writes one entry per new equiv-v1 class.

Sets in the table:

  n = 47   Djokovic, Skew-Hadamard matrices of orders 188 and 388 exist,
           Int. Math. Forum 3 (2008) 1063-1068 (arXiv:0704.0640), Propositions
           2.1 and 2.2: four 3-(47; 30, 22, 22; 39) and 3-(47; 21, 19, 19; 24)
           difference families completed by the Paley skew (47; 23; 11) set.
  n = 47   Djokovic, Supplementary difference sets with symmetry for Hadamard
           matrices, Oper. Matrices 3 (2009) 557-569 (arXiv:0903.5053),
           Section 5.4: the (47; 23, 21, 19, 19; 35) SDS of type (ks**).
  n = 127  The same paper, Section 5.7: the (127; 63, 57, 57, 57; 107) SDS of
           type (ks**) built from the Paley set and unions of cosets of the
           subgroup H = <2> of order 7 in Z_127^*.
  n = 127  Good matrices (type ksss). The existence source is Djokovic, Good
           matrices of orders 33, 35 and 127, JCMCC 14 (1993) 145-152, which is
           not available online. The rows here were not transcribed from it:
           they are the unique equiv-v1 class of (ksss) quadruples whose blocks
           are unions of cosets of H (plus 0 in the symmetric blocks), the same
           ansatz as Section 5.7 of the 2009 paper, found by an exhaustive
           search over that ansatz (512 skew by 126 symmetric choices). The
           entry notes say so.

Three archived files under evidence/literature/ hold the rest:

  orbit-sets-145-267.txt  twenty difference families at n = 145, 151, 191, 213,
           219, 239, 247, 251, and 267 that their sources print as unions of
           orbits of a multiplier subgroup. The file gives each source, the
           index sets as printed, and the misprint at n = 247. Three families
           were read in SageMath, because the papers it credits them to were
           not available.
  spence-planar-183.txt   the skew quadruple at n = 183 from Theorem 3 of
           Spence, Skew-Hadamard matrices of the Goethals-Seidel type, Canad.
           J. Math. 27 (1975) 555-560, with the script that generated it.
  orbit-sets-19-271.txt   sixty-eight more difference families of Djokovic, in
           the format of the first file: twenty-two with a skew set, from
           papers of 1992 to 2008, and forty-six from a preprint of 2024. Ten
           were read in SageMath. The file gives five misprints of the
           preprint.

The entries of the first two are dated 2026-12-24, and those of the third
2026-12-25.

    uv run python tools/import_literature_rows.py [--dry-run]
"""

import argparse
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import NotRequired, TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.import_dashboard import store
from verify.common import ROOT, JSONObject, Rows, digest
from verify.equivalence import canonical, fingerprint
from verify.gs_verify import memberships, validate_rows
from verify.model import validate

SUBMITTER = "vprusso"
DATE = "2026-11-14"


class LiteratureSet(TypedDict):
    """One published quadruple, given as the four sets of positions of -1."""

    n: int
    label: str
    parameters: str
    source: dict[str, str]
    discovered_by: list[str]
    sets: list[list[int]]
    expect: str
    notes: NotRequired[str]


DJOKOVIC_2008 = {
    "title": "Djokovic, Skew-Hadamard matrices of orders 188 and 388 exist, Int. Math. Forum 3 (2008) 1063-1068",
    "url": "https://arxiv.org/abs/0704.0640",
}
DJOKOVIC_2009 = {
    "title": "Djokovic, Supplementary difference sets with symmetry for Hadamard matrices, "
    "Oper. Matrices 3 (2009) 557-569",
    "url": "https://arxiv.org/abs/0903.5053",
}
DJOKOVIC_1993 = {
    "title": "Djokovic, Good matrices of orders 33, 35 and 127, JCMCC 14 (1993) 145-152",
    "url": "https://arxiv.org/abs/1811.05094",
}


def paley(n: int) -> list[int]:
    return sorted({(x * x) % n for x in range(1, n)})


# Cosets of H = <2> (order 7) in Z_127^*, indexed as in Djokovic 2009, Section 5.7:
# alpha_{2i} = r_i H and alpha_{2i+1} = -r_i H for r_i = 1, 3, 5, 7, 9, 11, 13, 19, 21.
COSET_REPS = [1, 3, 5, 7, 9, 11, 13, 19, 21]


def coset(index: int, n: int = 127) -> set[int]:
    r = COSET_REPS[index // 2] * (-1 if index % 2 else 1)
    return {(r * pow(2, i, n)) % n for i in range(7)}


def coset_union(indices: list[int], with_zero: bool, n: int = 127) -> list[int]:
    out: set[int] = {0} if with_zero else set()
    for k in indices:
        out |= coset(k, n)
    return sorted(out)


# fmt: off
TABLE: list[LiteratureSet] = [
    {
        "n": 47,
        "label": "Djokovic 2008, Proposition 2.1, family {X1, X2, X3}",
        "parameters": "(47; 23, 30, 22, 22; 50), type (k***)",
        "source": DJOKOVIC_2008,
        "discovered_by": ["Djokovic 2008, Proposition 2.1 (X), with the Paley skew set"],
        "sets": [
            paley(47),
            [2, 3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 17, 18, 19, 20, 21, 22, 25, 27, 30,
             31, 33, 35, 37, 38, 39, 40, 42, 43, 44],
            [1, 3, 6, 7, 8, 11, 13, 14, 15, 19, 20, 21, 24, 27, 30, 33, 39, 41, 43, 44, 45, 46],
            [3, 6, 8, 10, 11, 12, 14, 20, 21, 23, 24, 25, 26, 27, 30, 31, 32, 34, 35, 41, 42, 45],
        ],
        "expect": "skew-sds",
    },
    {
        "n": 47,
        "label": "Djokovic 2008, Proposition 2.1, family {Y1, Y2, Y3}",
        "parameters": "(47; 23, 30, 22, 22; 50), type (k***)",
        "source": DJOKOVIC_2008,
        "discovered_by": ["Djokovic 2008, Proposition 2.1 (Y), with the Paley skew set"],
        "sets": [
            paley(47),
            [1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14, 15, 17, 18, 19, 21, 23, 24, 25, 27,
             28, 29, 30, 31, 35, 38, 41, 43, 44, 46],
            [3, 6, 7, 8, 10, 11, 12, 16, 22, 25, 26, 31, 32, 33, 34, 37, 39, 41, 42, 43, 44, 46],
            [3, 7, 12, 13, 15, 16, 18, 20, 21, 23, 25, 26, 27, 28, 32, 35, 38, 39, 42, 44, 45, 46],
        ],
        "expect": "skew-sds",
    },
    {
        "n": 47,
        "label": "Djokovic 2008, Proposition 2.2, family {P1, P2, P3}",
        "parameters": "(47; 23, 21, 19, 19; 35), type (k***)",
        "source": DJOKOVIC_2008,
        "discovered_by": ["Djokovic 2008, Proposition 2.2 (P), with the Paley skew set"],
        "sets": [
            paley(47),
            [0, 2, 4, 5, 9, 10, 12, 16, 17, 19, 21, 22, 23, 25, 27, 28, 35, 36, 37, 43, 46],
            [0, 1, 2, 6, 8, 9, 11, 15, 16, 19, 25, 32, 33, 35, 36, 37, 38, 40, 44],
            [1, 2, 3, 4, 5, 6, 7, 10, 11, 16, 18, 22, 24, 28, 31, 35, 38, 40, 43],
        ],
        "expect": "skew-sds",
    },
    {
        "n": 47,
        "label": "Djokovic 2008, Proposition 2.2, family {Q1, Q2, Q3}",
        "parameters": "(47; 23, 21, 19, 19; 35), type (k***)",
        "source": DJOKOVIC_2008,
        "discovered_by": ["Djokovic 2008, Proposition 2.2 (Q), with the Paley skew set"],
        "sets": [
            paley(47),
            [4, 5, 6, 8, 11, 12, 15, 20, 21, 23, 25, 26, 28, 29, 30, 31, 32, 36, 39, 41, 43],
            [1, 2, 5, 7, 13, 14, 21, 22, 24, 26, 31, 32, 35, 36, 37, 39, 40, 42, 46],
            [1, 2, 3, 4, 5, 9, 12, 18, 20, 21, 24, 25, 32, 34, 38, 39, 43, 44, 46],
        ],
        "expect": "skew-sds",
    },
    {
        "n": 47,
        "label": "Djokovic 2009, Section 5.4",
        "parameters": "(47; 23, 21, 19, 19; 35), type (ks**)",
        "source": DJOKOVIC_2009,
        "discovered_by": ["Djokovic 2009, Section 5.4"],
        "sets": [
            [1, 2, 3, 4, 6, 7, 8, 9, 12, 14, 16, 17, 18, 21, 24, 25, 27, 28, 32, 34, 36, 37, 42],
            [0, 6, 8, 10, 11, 14, 17, 18, 19, 21, 23, 24, 26, 28, 29, 30, 33, 36, 37, 39, 41],
            [0, 1, 2, 5, 6, 8, 9, 15, 16, 19, 21, 23, 27, 28, 33, 36, 38, 39, 40],
            [0, 2, 3, 4, 7, 8, 9, 10, 12, 18, 21, 23, 24, 25, 26, 30, 34, 35, 44],
        ],
        "expect": "skew-sds",
    },
    {
        "n": 127,
        "label": "Djokovic 2009, Section 5.7",
        "parameters": "(127; 63, 57, 57, 57; 107), type (ks**)",
        "source": DJOKOVIC_2009,
        "discovered_by": ["Djokovic 2009, Section 5.7, with the Paley skew set"],
        "sets": [
            paley(127),
            coset_union([0, 1, 2, 3, 6, 7, 16, 17], True),
            coset_union([4, 6, 7, 11, 13, 14, 15, 16], True),
            coset_union([0, 4, 5, 7, 11, 12, 15, 16], True),
        ],
        "expect": "skew-sds",
        "notes": (
            "Blocks 2 to 4 are {0} together with the cosets alpha_k, k in J_i, of the "
            "subgroup H = <2> of order 7 in Z_127^*, with J_1 = {0, 1, 2, 3, 6, 7, 16, 17}, "
            "J_2 = {4, 6, 7, 11, 13, 14, 15, 16}, J_3 = {0, 4, 5, 7, 11, 12, 15, 16} and the "
            "coset numbering of the paper. The rows are stored in canonical form under equiv-v1."
        ),
    },
    {
        "n": 127,
        "label": "good matrices over the cosets of <2> (Djokovic 1993 ansatz)",
        "parameters": "(127; 63, 57, 57, 57; 107), type (ksss)",
        "source": DJOKOVIC_1993,
        "discovered_by": [
            "Djokovic 1993 proved existence; these rows are the unique equiv-v1 class with "
            "blocks that are unions of cosets of <2> in Z_127^*, found by tools/import_literature_rows.py"
        ],
        "sets": [
            coset_union([0, 2, 5, 6, 8, 10, 13, 14, 16], False),
            coset_union([2, 3, 6, 7, 8, 9, 10, 11], True),
            coset_union([2, 3, 10, 11, 12, 13, 16, 17], True),
            coset_union([6, 7, 8, 9, 12, 13, 16, 17], True),
        ],
        "expect": "good",
        "notes": (
            "Not transcribed from the 1993 paper, which is not available online; the URL "
            "points to a survey that cites it. The skew block is a union of nine cosets of "
            "H = <2> (one from each pair {alpha_{2i}, alpha_{2i+1}}) and each symmetric block "
            "is {0} with four pairs, the ansatz of Djokovic 2009, Section 5.7. An exhaustive "
            "search over this ansatz finds 18 solutions in a single equiv-v1 class. The rows "
            "are stored in canonical form under equiv-v1."
        ),
    },
]
# fmt: on

LITERATURE = ROOT / "evidence/literature"
ORBIT_SETS = "orbit-sets-145-267.txt"
MORE_ORBIT_SETS = "orbit-sets-19-271.txt"
SPENCE_ROWS = "spence-planar-183.txt"

DJOKOVIC_1994 = {
    "title": "Djokovic, Five new orders for Hadamard matrices of skew type, Australas. J. Combin. 10 (1994) 259-264",
    "url": "https://ajc.maths.uq.edu.au/pdf/10/ocr-ajc-v10-p259.pdf",
}
DJOKOVIC_2008_ORDERS = {
    "title": "Djokovic, Skew-Hadamard matrices of orders 436, 580, and 988 exist, J. Combin. Des. 16 (2008) 493-498",
    "url": "https://arxiv.org/abs/0706.1973",
}
DJOKOVIC_2008_764 = {
    "title": "Djokovic, Hadamard matrices of order 764 exist, Combinatorica 28 (2008) 487-489",
    "url": "https://arxiv.org/abs/math/0703312",
}
DGK_2014 = {
    "title": "Djokovic, Golubitsky, Kotsireas, Some new orders of Hadamard and skew-Hadamard matrices, "
    "J. Combin. Des. 22 (2014) 270-277",
    "url": "https://arxiv.org/abs/1301.3671",
}
DK_2016 = {
    "title": "Djokovic, Kotsireas, A class of cyclic (v; k1, k2, k3; lambda) difference families with "
    "v = 3 (mod 4) a prime, Spec. Matrices 4 (2016) 317-325",
    "url": "https://arxiv.org/abs/1511.08734",
}
BALONIN_2018 = {
    "title": "Balonin, Djokovic, Symmetric Hadamard matrices of orders 268, 412, 436 and 604, "
    "Information and Control Systems 2018, no. 4, 2-8",
    "url": "https://arxiv.org/abs/1803.08787",
}
DJOKOVIC_2022 = {
    "title": "Djokovic, Some new symmetric Hadamard matrices, Information and Control Systems 2022, no. 2, 2-10",
    "url": "https://arxiv.org/abs/2101.05429",
}
DJOKOVIC_1992 = {
    "title": "Djokovic, Ten new orders for Hadamard matrices of skew type, Publ. Elektroteh. Fak., Univ. Beogr., "
    "Ser. Mat. 3 (1992) 47-59 (not available; the sets were read in the other source)",
    "url": "https://zbmath.org/0776.05023",
}
DJOKOVIC_1992_SKEW = {
    "title": "Djokovic, Skew Hadamard matrices of order 4 x 37 and 4 x 43, J. Combin. Theory Ser. A 61 (1992) 319-321 "
    "(not available; the sets were read in the other source)",
    "url": "https://doi.org/10.1016/0097-3165(92)90029-T",
}
DJOKOVIC_1992_NEW = {
    "title": "Djokovic, Construction of some new Hadamard matrices, Bull. Austral. Math. Soc. 45 (1992) 327-332",
    "url": "https://doi.org/10.1017/S0004972700030185",
}
DJOKOVIC_2024 = {
    "title": "Djokovic, Two classes of Hadamard matrices of Goethals-Seidel type, preprint, version 3 (2024)",
    "url": "https://arxiv.org/abs/2404.14375",
}
DJOKOVIC_1994_956 = {
    "title": "Djokovic, Two Hadamard matrices of order 956 of Goethals-Seidel type, Combinatorica 14 (1994) 375-377 "
    "(not available; the sets were read in the other source)",
    "url": "https://doi.org/10.1007/BF01212983",
}
SAGE_FILE = "src/sage/combinat/designs/difference_family.py"
SAGE_COMMIT = "592a6a7341d3063dfc135deed2946b029a629eb5"
SAGE = {
    "title": f"SageMath, {SAGE_FILE}, stored supplementary difference sets",
    "url": f"https://raw.githubusercontent.com/sagemath/sage/{SAGE_COMMIT}/{SAGE_FILE}",
    "commit": SAGE_COMMIT,
    "source_path": SAGE_FILE,
}
PROPUS = "the first set is symmetric and the second and third are equal, the form of the propus array"
MISPRINT = (
    "The source prints 233 in the orbit of 2 under H, which has 223, a misprint that SageMath also records. With 223 "
    "the index sets give the element lists that the source prints for all four sets"
)
VIA_SAGE = "The paper was not available, and the sets are the ones that SageMath credits to it"

type OrbitRow = tuple[str, str, list[dict[str, str]], str, str]

# (family in ORBIT_SETS, track, sources, credit, note). The archived file gives the sets.
ORBIT_TABLE: list[OrbitRow] = [
    (
        "145-A",
        "skew-sds",
        [DJOKOVIC_2008_ORDERS],
        "Djokovic 2008, Skew-Hadamard matrices of orders 436, 580, and 988, Section 3 (A1, A2, A3, A4)",
        "A1 is skew",
    ),
    (
        "145-B",
        "skew-sds",
        [DJOKOVIC_2008_ORDERS],
        "Djokovic 2008, Skew-Hadamard matrices of orders 436, 580, and 988, Section 3 (B1, B2, B3, B4)",
        "B1 is skew",
    ),
    ("151-d", "skew-sds", [DJOKOVIC_1994], "Djokovic 1994, family (d)", "The first set is skew"),
    ("151-e", "general", [DJOKOVIC_1994], "Djokovic 1994, family (e)", "No set is skew"),
    ("151-f", "general", [DJOKOVIC_1994], "Djokovic 1994, family (f)", "No set is skew"),
    (
        "151-propus",
        "general",
        [BALONIN_2018],
        "Balonin and Djokovic 2018, Section 3, v = 151",
        f"No set is skew; {PROPUS}",
    ),
    (
        "191-1",
        "general",
        [DJOKOVIC_2008_764],
        "Djokovic 2008, Hadamard matrices of order 764, the first of two families",
        "No set is skew",
    ),
    (
        "191-2",
        "general",
        [DJOKOVIC_2008_764],
        "Djokovic 2008, Hadamard matrices of order 764, the second of two families",
        "No set is skew",
    ),
    ("191-propus", "general", [DJOKOVIC_2022], "Djokovic 2022, Section 2, v = 191", f"No set is skew; {PROPUS}"),
    ("213", "skew-sds", [DGK_2014], "Djokovic, Golubitsky, and Kotsireas 2014, Section 3.1", "The last set is skew"),
    ("219", "skew-sds", [DJOKOVIC_1992, SAGE], "Djokovic 1992, Ten new orders", f"{VIA_SAGE}. The first set is skew"),
    *(
        (
            f"239-{k}",
            "skew-sds",
            [DK_2016],
            f"Djokovic and Kotsireas 2016, Section 3 (J{k}, K{k}, L{k}), with the nonzero squares modulo 239",
            "The first set is the skew set of nonzero squares, as in the source",
        )
        for k in (1, 2, 3)
    ),
    (
        "239-1994",
        "general",
        [DJOKOVIC_1994_956, SAGE],
        "Djokovic 1994, Two Hadamard matrices of order 956",
        f"{VIA_SAGE}. No set is skew",
    ),
    (
        "247-A",
        "skew-sds",
        [DJOKOVIC_2008_ORDERS],
        "Djokovic 2008, Skew-Hadamard matrices of orders 436, 580, and 988, Section 4 (A1, A2, A3, A4)",
        f"A1 is skew. {MISPRINT}",
    ),
    (
        "247-B",
        "skew-sds",
        [DJOKOVIC_2008_ORDERS],
        "Djokovic 2008, Skew-Hadamard matrices of orders 436, 580, and 988, Section 4 (B1, B2, B3, B4)",
        f"B1 is skew. {MISPRINT}",
    ),
    (
        "251-1",
        "general",
        [DGK_2014],
        "Djokovic, Golubitsky, and Kotsireas 2014, Section 3.2, the first of two families",
        "No set is skew",
    ),
    (
        "251-2",
        "general",
        [DGK_2014],
        "Djokovic, Golubitsky, and Kotsireas 2014, Section 3.2, the second of two families",
        "No set is skew",
    ),
    ("267", "skew-sds", [DJOKOVIC_1992, SAGE], "Djokovic 1992, Ten new orders", f"{VIA_SAGE}. The first set is skew"),
]

# The same for MORE_ORBIT_SETS, without the families of the 2024 preprint, which two_classes adds.
MORE_ORBIT_TABLE: list[OrbitRow] = [
    *(
        (
            str(n),
            "skew-sds",
            [DJOKOVIC_1992_SKEW, SAGE],
            "Djokovic 1992, Skew Hadamard matrices of order 4 x 37 and 4 x 43",
            f"{VIA_SAGE}. {skew}",
        )
        for n, skew in ((37, "The first set is skew"), (43, "The first two sets are skew"))
    ),
    *(
        (
            str(n),
            "skew-sds",
            [DJOKOVIC_1992, SAGE],
            "Djokovic 1992, Ten new orders",
            f"{VIA_SAGE}. {'The first two sets are' if n == 217 else 'The first set is'} skew",
        )
        for n in (39, 49, 65, 93, 121, 129, 133, 217)
    ),
    *(
        (
            str(n),
            "skew-sds",
            [DJOKOVIC_1992_NEW],
            f"Djokovic 1992, Construction of some new Hadamard matrices, case n = {n}",
            "The first set is skew",
        )
        for n in (67, 113, 127, 157, 163, 181, 241)
    ),
    ("103", "skew-sds", [DJOKOVIC_1994], "Djokovic 1994, family (c)", "The first set is skew"),
    *(
        (
            f"97-{name}",
            "skew-sds",
            [DJOKOVIC_2008],
            "Djokovic 2008, Skew-Hadamard matrices of orders 188 and 388, Section 3, index sets "
            f"{letter}0 to {letter}3",
            "The first set is skew",
        )
        for name, letter in (("A", "J"), ("B", "K"))
    ),
    *(
        (
            f"109-{name}",
            "skew-sds",
            [DJOKOVIC_2008_ORDERS],
            "Djokovic 2008, Skew-Hadamard matrices of orders 436, 580, and 988, Section 2 "
            f"({name}1, {name}2, {name}3, {name}4)",
            f"{name}1 is skew",
        )
        for name in "AB"
    ),
]
# How many families of each kind the 2024 preprint prints at each n with a family in MORE_ORBIT_SETS.
PRINTED_2024 = {
    "spin": {19: 12, 21: 2, 31: 2, 39: 2, 61: 1, 73: 2, 79: 2, 91: 7, 93: 1, 129: 1, 271: 2},
    "slide": {25: 1, 27: 2, 31: 1, 43: 3, 49: 2, 61: 2, 73: 1, 129: 1, 211: 2},
}
MISPRINTS_2024 = {
    "79-spin-1": "The source prints the multiplier as 12, with which the sets fail. Of all multipliers only 15, and "
    "those that give the same sets, pass",
    "91-spin-1": "The source prints the multiplier as 9 and H as {1, 16, 74}, with which the sets do not have the "
    "printed sizes. With 16 and {1, 9, 81}, which it prints for another family at this n, they have those sizes and "
    "pass",
    "27-slide-2": "The source prints the multiplier as 7, with which the sets fail. Of all multipliers only 11 and -11 "
    "pass",
    "43-slide-1": "The source prints the multiplier as 3, with which the sets fail. Of all multipliers only 4 and -4, "
    "and those that give the same sets, pass",
    "211-slide-2": "The source leaves 0 out of the first set, which then has 90 elements where it prints 91. With 0 "
    "added the sets pass",
}
SKEW_SETS = {
    (): "No set is skew",
    (0,): "The first set is skew",
    (1, 2, 3): "The last three sets are skew",
}


class Published(TypedDict):
    """One published quadruple as rows, with everything its entry records."""

    n: int
    label: str
    expect: str
    rows: Rows
    discovered_by: list[str]
    sources: list[JSONObject]
    notes: str


def orbit_families(text: str) -> dict[str, tuple[int, str, list[list[int]]]]:
    """The families of an archived file of orbit unions: {name: (n, note on its parameters, sets)}.

    The header of the file states its format.
    """
    families = {}
    for block in text.split("\n\n"):
        lines = [line.split() for line in block.splitlines() if line and not line.startswith("#")]
        if not lines:
            continue
        name, n, sizes, lam = lines[0][1], int(lines[0][2]), lines[0][4:8], lines[0][9]
        subgroup: list[int] = []
        cosets: list[int] = []
        multiplier = 0
        sets: list[list[int]] = []
        for key, *rest in lines[1:]:
            if rest == ["squares"]:
                sets.append(paley(n))
                continue
            values = [int(x) for x in rest]
            if key == "H":
                subgroup = values
            elif key == "cosets":
                cosets = values
            elif key == "mu":
                multiplier = values[0]
                for _ in range(2):
                    sets.append(sorted(multiplier * x % n for x in sets[-1]))
            else:
                if key == "J":
                    values = [cosets[j // 2] * (-1 if j % 2 else 1) for j in values]
                sets.append(sorted({a * h % n for a in values for h in subgroup}))
        if sorted(len(s) for s in sets) != sorted(int(k) for k in sizes) or sum(len(s) for s in sets) != n + int(lam):
            raise ValueError(f"the sets of family {name} do not have the archived sizes")
        note = f"Parameters ({n}; {', '.join(sizes)}; {lam})."
        if len(subgroup) > 1:
            note += (
                f" Each set is a union of orbits of the multiplier subgroup H = {{{', '.join(map(str, subgroup))}}} "
                f"of the units modulo {n}."
            )
        if multiplier:
            note += f" The third set is {multiplier} times the second, and the fourth is {multiplier} times the third."
        families[name] = (n, note, sets)
    return families


def two_classes(families: dict[str, tuple[int, str, list[list[int]]]]) -> Iterator[OrbitRow]:
    """The rows of MORE_ORBIT_TABLE for the 2024 preprint, whose families are named n-kind-place."""
    for name, (n, _, sets) in families.items():
        _, _, kind = name.partition("-")
        kind, _, place = kind.partition("-")
        if kind not in PRINTED_2024:
            continue
        section = 4 if kind == "slide" else 2 if n < 100 else 3
        printed = PRINTED_2024[kind][n]
        family = f"family {place} of {printed}" if printed > 1 else "the family"
        skew = tuple(
            k for k, s in enumerate(sets) if sorted({0, *s, *(-x % n for x in s)}) == list(range(n)) and 2 * len(s) < n
        )
        note = SKEW_SETS[skew] + (f". {MISPRINTS_2024[name]}" if name in MISPRINTS_2024 else "")
        credit = f"Djokovic 2024, Two classes of Hadamard matrices, Section {section}, {family} at n = {n}"
        yield name, "skew-sds" if skew else "general", [DJOKOVIC_2024], credit, note


def archived(source: dict[str, str], name: str) -> JSONObject:
    """The source with the archived file its rows were read from."""
    path = LITERATURE / name
    return {**source, "artifact": {"path": f"evidence/literature/{name}", "sha256": digest(path)}}


def published() -> Iterator[Published]:
    for item in TABLE:
        yield {
            "n": item["n"],
            "label": item["label"],
            "expect": item["expect"],
            "rows": rows_from_sets(item["n"], item["sets"]),
            "discovered_by": item["discovered_by"],
            "sources": [item["source"]],
            "notes": item.get(
                "notes",
                f"Parameters {item['parameters']}. Rows follow x_i = -1 for i in the "
                "published set and +1 otherwise, then canonical form under equiv-v1.",
            ),
        }
    families = orbit_families((LITERATURE / ORBIT_SETS).read_text())
    more = orbit_families((LITERATURE / MORE_ORBIT_SETS).read_text())
    rows = [(ORBIT_SETS, families[row[0]], row) for row in ORBIT_TABLE]
    rows += [(MORE_ORBIT_SETS, more[row[0]], row) for row in (*MORE_ORBIT_TABLE, *two_classes(more))]
    for archive, (n, parameters, sets), (name, expect, sources, credit, note) in rows:
        read = "with that correction" if name in MISPRINTS_2024 else "as they were read"
        yield {
            "n": n,
            "label": credit,
            "expect": expect,
            "rows": rows_from_sets(n, sets),
            "discovered_by": [credit],
            "sources": [*sources[:-1], archived(sources[-1], archive)],
            "notes": (
                f"{parameters} {note}. Rows follow x_i = -1 for i in the published set and +1 otherwise, then "
                f"canonical form under equiv-v1. The archived file gives the index sets {read}. "
                "A published construction, not a new result."
            ),
        }
    line = (LITERATURE / SPENCE_ROWS).read_text().splitlines()[-1]
    yield {
        "n": 183,
        "label": "Spence 1975, Theorem 3 with q = 13",
        "expect": "skew-sds",
        "rows": validate_rows([[1 if c == "+" else -1 for c in row] for row in line.split(",")], 183),
        "discovered_by": [
            "Spence 1975, Theorem 3 with q = 13, using the complementary difference sets of Szekeres 1969; rows "
            f"generated by the script recorded in evidence/literature/{SPENCE_ROWS}"
        ],
        "sources": [
            archived(
                {
                    "title": "Spence, Skew-Hadamard matrices of the Goethals-Seidel type, "
                    "Canad. J. Math. 27 (1975) 555-560",
                    "url": "https://doi.org/10.4153/CJM-1975-066-9",
                },
                SPENCE_ROWS,
            ),
            {
                "title": "Szekeres, Tournaments and Hadamard matrices, Enseign. Math. 15 (1969) 269-278",
                "url": "https://doi.org/10.5169/seals-43227",
            },
        ],
        "notes": (
            "Theorem 3 of the source gives a skew-Hadamard matrix of Goethals-Seidel type of order 4v, for "
            "v = 1 + q + q^2, from a cyclic projective plane of order q^2 and two complementary difference sets in the "
            "cyclic group of order v, and the source names order 732 for q = 13. The first two rows come from the "
            "complementary difference sets of Szekeres for the prime 2v + 1 = 367, and the first of them is skew. The "
            "other two come from a planar difference set of the integers modulo 28731, reduced modulo 183. The rows "
            "were generated from the theorem and not transcribed, then put in canonical form under equiv-v1. "
            "A published construction, not a new result."
        ),
    }


def rows_from_sets(n: int, sets: list[list[int]]) -> Rows:
    return validate_rows([[-1 if j in set(s) else 1 for j in range(n)] for s in sets], n)


def board_classes(n: int) -> dict[Rows, str]:
    found: dict[Rows, str] = {}
    for path in sorted((ROOT / "quadruples").glob("*.json")):
        doc = json.loads(path.read_text())
        if doc.get("type") == "quadruple" and doc.get("n") == n:
            found[canonical(validate_rows([list(r) for r in doc["rows"]], n))] = doc["id"]
    return found


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=DATE)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    seen: dict[int, dict[Rows, str]] = {}
    for item in published():
        n, rows = item["n"], item["rows"]
        tracks = memberships(rows)
        if item["expect"] not in tracks:
            raise ValueError(f"{item['label']}: expected {item['expect']}, got {tracks}")
        rep = canonical(rows)
        existing = board_classes(n)
        existing.update(seen.get(n, {}))
        sizes = [row.count(-1) for row in rows]
        if rep in existing:
            print(f"n={n} {item['label']}: already on the board as {existing[rep]}")
            continue
        quad_id = f"n{n}-{fingerprint(rep)[3:23]}"
        seen.setdefault(n, {})[rep] = quad_id
        print(f"n={n} {item['label']}: sizes {sizes}, memberships {tracks}, new entry {quad_id}")
        if a.dry_run:
            continue
        doc = validate(
            {
                "schema_version": 1,
                "n": n,
                "group": {"kind": "cyclic", "invariant_factors": [n]},
                "submitted_by": SUBMITTER,
                "submitted_at": a.date,
                "discovered_by": item["discovered_by"],
                "sources": item["sources"],
                "equivalence": "equiv-v1",
                "id": quad_id,
                "type": "quadruple",
                "rows": [list(r) for r in rep],
                "notes": item["notes"],
            }
        )
        store(ROOT / f"quadruples/{quad_id}.json", doc, rows_may_match=True)


if __name__ == "__main__":
    main()
