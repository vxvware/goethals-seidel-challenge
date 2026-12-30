#!/usr/bin/env python3
"""Check the data of "Skew Hadamard matrices of order 356".

usage: python3 check356.py [quadruples356.txt [skew356.txt]]
       python3 check356.py --write FILE [R] [reversed] [transposed]

Let C_i = {3^(8k+i) mod 89 : k = 0, ..., 10}, let a be the sequence that is -1
exactly on C_2, C_4, C_5, C_7 and 1 elsewhere, and let a' be the sequence that
is -1 exactly on C_4, C_5, C_6, C_7 and 1 elsewhere. The script checks that a
and a' are of skew type (entry 0 is 1 and entry -j is minus entry j), that
quadruples356.txt holds COUNT quadruples (x, b, c, d) of sequences with entries
+1 or -1, and that in every quadruple x is a or a', the row sums of x, b, c, d
are 1, 3, 11, 15 or 1, 7, 9, 15, and the periodic autocorrelations of x, b, c,
d add up to 0 at every nonzero shift. For each quadruple r it builds the
Goethals-Seidel array G_r of the circulant matrices of x, b, c, d and the array
G'_r in which d is replaced by its reversal d*, where d*_j = d_{-j}, and checks
that each of the four matrices M = G_r, G'_r, G_r^T, G'_r^T satisfies
M M^T = 356 I and M + M^T = 2 I. It then checks that skew356.txt is G_1, and
that [[G_1, G_1], [-G_1^T, G_1^T]] is a skew Hadamard matrix of order 712. It
stops with a nonzero exit status at the first check that fails. All arithmetic
is on integers. Python 3.6 or later, no other packages.

With --write it writes G_R (R = 1 by default) to FILE, one row per line with +
for 1 and - for -1, the format profile4.c reads. With "reversed" it writes G'_R
instead, and with "transposed" the transpose of the matrix.
"""
import os
import sys

N = 89
COUNT = 41
ROW_SUMS = ([1, 3, 11, 15], [1, 7, 9, 15])
USAGE = """usage: python3 check356.py [quadruples356.txt [skew356.txt]]
       python3 check356.py --write FILE [R] [reversed] [transposed]"""


def check(ok, message):
    if not ok:
        sys.exit("check failed: " + message)


def read_quadruples(path):
    rows = []
    for line in open(path):
        line = line.strip()
        if line and not line.startswith("#"):
            if len(line) != N or set(line) - {"+", "-"}:
                sys.exit("bad row in %s: %r" % (path, line))
            rows.append([1 if ch == "+" else -1 for ch in line])
    if not rows or len(rows) % 4:
        sys.exit("%s: expected a positive multiple of 4 rows" % path)
    return [rows[i:i + 4] for i in range(0, len(rows), 4)]


def class_sequence(neg):
    """The sequence that is -1 exactly on the classes C_i with i in neg."""
    minus = {pow(3, 8 * k + i, N) for i in neg for k in range(11)}
    return [-1 if j in minus else 1 for j in range(N)]


def reverse(x):
    return [x[-j % N] for j in range(N)]


def paf(x, s):
    return sum(x[j] * x[(j + s) % N] for j in range(N))


def circulant(x):
    return [[x[(j - i) % N] for j in range(N)] for i in range(N)]


def transpose(m):
    return [list(r) for r in zip(*m)]


def times_r(m):
    # m R, where R is the back-diagonal permutation matrix: column j of m R is
    # column N - 1 - j of m.
    return [r[::-1] for r in m]


def neg(m):
    return [[-v for v in r] for r in m]


def gs_array(a, b, c, d):
    A, B, C, D = (circulant(x) for x in (a, b, c, d))
    BR, CR, DR = times_r(B), times_r(C), times_r(D)
    BtR, CtR, DtR = (times_r(transpose(X)) for X in (B, C, D))
    blocks = [
        [A, BR, CR, DR],
        [neg(BR), A, DtR, neg(CtR)],
        [neg(CR), neg(DtR), A, BtR],
        [neg(DR), CtR, neg(BtR), A],
    ]
    return [sum((blk[i] for blk in brow), []) for brow in blocks for i in range(N)]


def is_skew_hadamard(g):
    n = len(g)
    if any(len(r) != n or set(r) - {1, -1} for r in g):
        return False
    if any(g[i][j] + g[j][i] != (2 if i == j else 0)
           for i in range(n) for j in range(i, n)):
        return False
    # Rows as bit masks of their -1 entries: the inner product of rows u and v
    # is n - 2 * (number of positions where they differ).
    masks = [sum(1 << j for j, v in enumerate(r) if v < 0) for r in g]
    for i in range(n):
        for j in range(i, n):
            dot = n - 2 * bin(masks[i] ^ masks[j]).count("1")
            if dot != (n if i == j else 0):
                return False
    return True


def matrix_text(g):
    return "".join("".join("+" if v > 0 else "-" for v in r) + "\n" for r in g)


def write_matrix(quads, path, options):
    r = 1
    if options and options[0].isdigit():
        r, options = int(options[0]), options[1:]
    if options not in ([], ["reversed"], ["transposed"],
                       ["reversed", "transposed"]):
        sys.exit(USAGE)
    if not 1 <= r <= len(quads):
        sys.exit("R must be between 1 and %d" % len(quads))
    a, b, c, d = quads[r - 1]
    g = gs_array(a, b, c, reverse(d) if "reversed" in options else d)
    if "transposed" in options:
        g = transpose(g)
    with open(path, "w") as f:
        f.write(matrix_text(g))


def main(argv):
    here = os.path.dirname(os.path.abspath(__file__))
    if len(argv) > 2 and argv[1] == "--write":
        write_matrix(read_quadruples(os.path.join(here, "quadruples356.txt")),
                     argv[2], argv[3:])
        return 0
    if len(argv) > 3 or (len(argv) > 1 and argv[1].startswith("-")):
        sys.exit(USAGE)
    qpath = argv[1] if len(argv) > 1 else os.path.join(here, "quadruples356.txt")
    mpath = argv[2] if len(argv) > 2 else os.path.join(here, "skew356.txt")
    firsts = (("a", class_sequence((2, 4, 5, 7))),
              ("a'", class_sequence((4, 5, 6, 7))))
    for name, x in firsts:
        check(x[0] == 1 and all(x[-j % N] == -x[j] for j in range(1, N)),
              "%s is not of skew type" % name)
    quads = read_quadruples(qpath)
    check(len(quads) == COUNT,
          "%s holds %d quadruples, not %d" % (qpath, len(quads), COUNT))
    for k, (a, b, c, d) in enumerate(quads, 1):
        first = [name for name, x in firsts if a == x]
        check(first, "quadruple %d: the first sequence is neither a nor a'" % k)
        sums = [sum(x) for x in (a, b, c, d)]
        check(sums in ROW_SUMS,
              "quadruple %d: row sums %s, not one of %s" % (k, sums, ROW_SUMS))
        check(all(paf(a, s) + paf(b, s) + paf(c, s) + paf(d, s) == 0
                  for s in range(1, N)),
              "quadruple %d: the autocorrelations do not add up to 0" % k)
        for last in (d, reverse(d)):
            g = gs_array(a, b, c, last)
            check(is_skew_hadamard(g) and is_skew_hadamard(transpose(g)),
                  "quadruple %d: an array or its transpose is not a skew "
                  "Hadamard matrix" % k)
        print("quadruple %d: first sequence %s, row sums %s, 4 skew Hadamard "
              "matrices of order %d" % (k, first[0], " ".join(map(str, sums)),
                                        4 * N))
    g = gs_array(*quads[0])
    check(open(mpath).read() == matrix_text(g),
          "%s is not the array of quadruple 1" % mpath)
    print("%s is the array of quadruple 1" % os.path.basename(mpath))
    gt = transpose(g)
    doubled = [r + r for r in g] + [[-v for v in r] + list(r) for r in gt]
    check(is_skew_hadamard(doubled),
          "[[G, G], [-G^T, G^T]] is not a skew Hadamard matrix")
    print("[[G, G], [-G^T, G^T]] is a skew Hadamard matrix of order %d"
          % len(doubled))
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
