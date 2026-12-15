"""Independent recheck of the stage-1 patterns and stage-2 solves of best_hkt2.

Reads the systems dumped by best_hkt2_dump (prefix.sys, prefix.meta) and, for
every sampled pair (a, d), rebuilds the equations from the definitions of the
paper (best_matrix_73.tex, Lemma stage1 and equations stage1, stage2), with
no code or tables of the engine:

* stage 1: sigma_mu(k) + sigma_mu(k/2) = 1 + u_a(k) + u_d(k) over F_2,
  k = 1..m; the patterns of the pair are its solutions with sigma_1 = 0 (N5),
  and they must be exactly the patterns the engine dumped for the pair;
* stage 2, for each pattern t: E_k is the set of j in R_k (one index of each
  orbit {j, -j-k} other than {0, -k}, -k/2 excluded) with sigma_j =
  sigma_{j+k}; f_k = (|E_k| - u_a(k) - u_d(k) + m)/2 must be an integer, and
  sum_{j in E_k} (beta_j + beta_{j+k}) = f_k over F_2 with beta_0 = 0 and
  beta_{-j} = beta_j + 1.  Solved by Gaussian elimination here; the full
  solution set is normalized as the engine normalizes b (N6: beta_1 = 0, N7:
  code(b) <= code(c) = code(b) xor t) and compared with the engine's verdict,
  nullity and candidate set.

u_x(k) = (n - PAF_x(k))/4 is computed from the PAF of the n-entry rows.

    uv run python research/starter/best/checks/systems_check.py <prefix> [--solutions file]
    uv run python research/starter/best/checks/systems_check.py --selftest <n>

--solutions takes the engine's output lines (A B C D words) and checks that
the system of each solution was dumped and holds its b code, in the engine's
set and in the one rebuilt here.  --selftest checks the stage-1 and stage-2
equations built here against random skew triples completed by a virtual d.
"""

import argparse
import random
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

MAXFREE = 20


def skew_row(code: int, n: int) -> list[int]:
    m = (n - 1) // 2
    x = [1] * n
    for j in range(1, m + 1):
        v = -1 if (code >> (j - 1)) & 1 else 1
        x[j] = v
        x[n - j] = -v
    return x


def sym_row(code: int, n: int) -> list[int]:
    m = (n - 1) // 2
    x = [1] * n
    x[0] = -1 if code & 1 else 1
    for j in range(1, m + 1):
        v = -1 if (code >> j) & 1 else 1
        x[j] = v
        x[n - j] = v
    return x


def u_values(x: list[int]) -> list[int]:
    """u_x(k) for k = 0..m (index 0 unused): PAF_x(k) = n - 4 u_x(k)."""
    n = len(x)
    m = (n - 1) // 2
    out = [0] * (m + 1)
    for k in range(1, m + 1):
        paf = sum(x[j] * x[(j + k) % n] for j in range(n))
        if (n - paf) % 4:
            raise SystemExit(f"PAF {paf} not congruent to n mod 4")
        out[k] = (n - paf) // 4
    return out


def mu(i: int, n: int) -> int:
    i %= n
    return i if i <= (n - 1) // 2 else n - i


def gf2_solve(rows: list[int], rhs: list[int], nvar: int) -> tuple[bool, int, list[int]]:
    """Solve rows . x = rhs over F_2 (row r is a bitmask over nvar unknowns).

    Returns (consistent, particular solution, kernel basis)."""
    aug = [(r & ((1 << nvar) - 1)) | ((b & 1) << nvar) for r, b in zip(rows, rhs, strict=True)]
    pivots: list[tuple[int, int]] = []  # (column, row value)
    rank = 0
    for c in range(nvar):
        pr = next((i for i in range(rank, len(aug)) if (aug[i] >> c) & 1), -1)
        if pr < 0:
            continue
        aug[rank], aug[pr] = aug[pr], aug[rank]
        for i in range(len(aug)):
            if i != rank and (aug[i] >> c) & 1:
                aug[i] ^= aug[rank]
        pivots.append((c, rank))
        rank += 1
    for i in range(rank, len(aug)):
        if aug[i] >> nvar & 1:
            return False, 0, []
    part = 0
    for c, r in pivots:
        if aug[r] >> nvar & 1:
            part |= 1 << c
    pivcols = {c for c, _ in pivots}
    basis = []
    for f in range(nvar):
        if f in pivcols:
            continue
        v = 1 << f
        for c, r in pivots:
            if (aug[r] >> f) & 1:
                v |= 1 << c
        basis.append(v)
    return True, part, basis


def span(part: int, basis: list[int]) -> list[int]:
    out = [part]
    for b in basis:
        out += [v ^ b for v in out]
    return out


def stage1_patterns(ua: list[int], ud: list[int], n: int) -> list[int] | None:
    """All patterns t (bit i-1 = sigma_i) solving equation stage1, with sigma_1 = 0."""
    m = (n - 1) // 2
    half = (n + 1) // 2  # 2^{-1} mod n
    rows, rhs = [], []
    for k in range(1, m + 1):
        row = 0
        for i in (mu(k, n), mu(k * half, n)):
            row ^= 1 << (i - 1)
        rows.append(row)
        rhs.append((1 + ua[k] + ud[k]) & 1)
    ok, part, basis = gf2_solve(rows, rhs, m)
    if not ok:
        return None
    return sorted(t for t in span(part, basis) if not t & 1)


def stage2_system(ua: list[int], ud: list[int], t: int, n: int) -> tuple[list[int], list[int]]:
    """Rows and right side of the stage-2 system in beta_1..beta_m (bit j-1)."""
    m = (n - 1) // 2
    half = (n + 1) // 2

    def sig(i: int) -> int:
        i %= n
        return 0 if i == 0 else (t >> (mu(i, n) - 1)) & 1

    def beta(i: int) -> tuple[int, int]:
        """beta_i as (mask over unknowns, constant)."""
        i %= n
        if i == 0:
            return 0, 0
        if i <= m:
            return 1 << (i - 1), 0
        return 1 << (n - i - 1), 1

    rows, rhs = [], []
    for k in range(1, m + 1):
        excl = {0, (-k) % n, (-k * half) % n}
        size_e, row, const = 0, 0, 0
        for j in range(n):
            if j in excl:
                continue
            partner = (-j - k) % n
            if partner == j:
                raise SystemExit("involution has an unexpected fixed point")
            if j > partner:  # one representative per orbit {j, -j-k}
                continue
            if sig(j) != sig(j + k):
                continue
            size_e += 1
            m1, c1 = beta(j)
            m2, c2 = beta(j + k)
            row ^= m1 ^ m2
            const ^= c1 ^ c2
        num = size_e - ua[k] - ud[k] + m
        if num % 2:
            raise ValueError(f"f_{k} is not an integer")
        rows.append(row)
        rhs.append(((num // 2) ^ const) & 1)
    return rows, rhs


@dataclass
class Sys:
    t: int
    verdict: str
    nullity: int
    cands: list[int] = field(default_factory=list)


@dataclass
class Tally:
    pairs: int = 0
    systems: int = 0
    mismatches: int = 0
    verdicts: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    nullity: dict[int, int] = field(default_factory=lambda: defaultdict(int))
    candidates: int = 0
    notes: list[str] = field(default_factory=list)

    def bad(self, msg: str) -> None:
        self.mismatches += 1
        if len(self.notes) < 20:
            self.notes.append(msg)


def check_pair(a: int, d: int, systems: list[Sys], n: int, tally: Tally) -> dict[int, set[int]]:
    """Check all patterns of one pair; return the normalized solution sets by pattern."""
    m = (n - 1) // 2
    ua = u_values(skew_row(a, n))
    ud = u_values(sym_row(d, n))
    tally.pairs += 1
    pats = stage1_patterns(ua, ud, n)
    tag = f"a {a:x} d {d:x}"
    if pats is None:
        tally.bad(f"{tag}: stage 1 has no solution but the engine solved the pair")
        return {}
    got = sorted(s.t for s in systems)
    if got != pats:
        tally.bad(f"{tag}: engine patterns {[hex(x) for x in got]} != stage-1 patterns {[hex(x) for x in pats]}")
    sets: dict[int, set[int]] = {}
    for s in systems:
        tally.systems += 1
        tally.verdicts[s.verdict] += 1
        rows, rhs = stage2_system(ua, ud, s.t, n)
        ok, part, basis = gf2_solve(rows, rhs, m)
        null = len(basis)
        if not ok:
            if s.verdict not in "TI":
                tally.bad(f"{tag} t {s.t:x}: engine {s.verdict} but the system is inconsistent")
            continue
        tally.nullity[null] += 1
        if s.verdict in "TI":
            tally.bad(f"{tag} t {s.t:x}: engine {s.verdict} but the system is consistent (nullity {null})")
            continue
        if s.nullity != null:
            tally.bad(f"{tag} t {s.t:x}: engine nullity {s.nullity}, here {null}")
        if s.verdict == "X":
            if null <= MAXFREE:
                tally.bad(f"{tag} t {s.t:x}: engine capped a system of nullity {null}")
            continue
        sols = {v for v in span(part, basis) if not v & 1 and v <= v ^ s.t}
        sets[s.t] = sols
        tally.candidates += len(s.cands)
        if len(set(s.cands)) != len(s.cands):
            tally.bad(f"{tag} t {s.t:x}: engine candidates repeat")
        if set(s.cands) != sols:
            eng = sorted(hex(x) for x in s.cands)
            tally.bad(f"{tag} t {s.t:x}: engine candidates {eng} != {sorted(hex(x) for x in sols)}")
    return sets


def read_sys(path: Path) -> tuple[list[tuple[int, int]], dict[tuple[int, int], list[Sys]]]:
    pairs: list[tuple[int, int]] = []
    systems: dict[tuple[int, int], list[Sys]] = defaultdict(list)
    with path.open() as f:
        for line in f:
            w = line.split()
            if w[0] == "P":
                pairs.append((int(w[1], 16), int(w[2], 16)))
            elif w[0] == "S":
                a, d, t = int(w[1], 16), int(w[2], 16), int(w[3], 16)
                nc = int(w[6])
                cands = [int(x, 16) for x in w[7 : 7 + nc]]
                if len(cands) != nc:
                    raise SystemExit(f"short candidate list: {line[:80]}")
                systems[(a, d)].append(Sys(t, w[4], int(w[5]), cands))
    return pairs, systems


def word_code(word: str, sym: bool) -> int:
    n = len(word)
    m = (n - 1) // 2
    if sym:
        return sum(1 << j for j in range(m + 1) if word[j] == "-")
    return sum(1 << (j - 1) for j in range(1, m + 1) if word[j] == "-")


def selftest(n: int, trials: int) -> int:
    """Random skew a, b, c and the virtual u_d = n - u_a - u_b - u_c: the pattern of
    (b, c) must solve stage 1, and b (normalized) must solve stage 2."""
    m = (n - 1) // 2
    rng = random.Random(12345)
    for _ in range(trials):
        a, b, c = (rng.getrandbits(m) for _ in range(3))
        ua, ub, uc = (u_values(skew_row(x, n)) for x in (a, b, c))
        ud = [0] + [n - ua[k] - ub[k] - uc[k] for k in range(1, m + 1)]
        t = b ^ c
        if t & 1:  # N5 by reversing c
            c ^= (1 << m) - 1
            t = b ^ c
        pats = stage1_patterns(ua, ud, n)
        if pats is None or t not in pats:
            print("selftest: stage 1 misses the pattern of a completing pair")
            return 1
        rows, rhs = stage2_system(ua, ud, t, n)
        ok, part, basis = gf2_solve(rows, rhs, m)
        if not ok or b not in span(part, basis):
            print("selftest: stage 2 misses b")
            return 1
        mask = (1 << m) - 1
        orbit = {b, b ^ mask, b ^ t, b ^ t ^ mask}
        if not orbit <= set(span(part, basis)):
            print("selftest: the all-ones vector or t is not in the stage-2 kernel")
            return 1
    print(f"selftest n={n}: {trials} random completing triples, stage 1 and stage 2 hold")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix", nargs="?")
    ap.add_argument("--solutions", type=Path)
    ap.add_argument("--selftest", type=int, metavar="N")
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument(
        "--force-from", type=Path, help="write the (a, d) pairs of these solution lines to PREFIX, then stop"
    )
    args = ap.parse_args()
    if args.force_from:
        out = []
        for line in args.force_from.read_text().split("\n"):
            w = line.split()
            if len(w) == 4:
                out.append(f"{word_code(w[0], False):x} {word_code(w[3], True):x}\n")
        Path(args.prefix).write_text("".join(out))
        return 0
    if args.selftest:
        return selftest(args.selftest, args.trials)
    pre = Path(args.prefix)
    meta = dict(line.split()[:2] for line in Path(f"{pre}.meta").read_text().splitlines())
    n = int(meta["n"])
    global MAXFREE
    MAXFREE = int(meta["maxfree"])
    pairs, systems = read_sys(Path(f"{pre}.sys"))
    tally = Tally()
    if len(set(pairs)) != len(pairs):
        tally.bad("a sampled pair is listed twice")
    if set(systems) - set(pairs):
        tally.bad("systems of a pair that has no P line")
    allsets: dict[tuple[int, int], dict[int, set[int]]] = {}
    for a, d in pairs:
        allsets[(a, d)] = check_pair(a, d, systems.get((a, d), []), n, tally)
    sol_ok = sol_n = 0
    if args.solutions:
        for line in args.solutions.read_text().split("\n"):
            w = line.split()
            if len(w) != 4:
                continue
            sol_n += 1
            a, b, c, d = word_code(w[0], False), word_code(w[1], False), word_code(w[2], False), word_code(w[3], True)
            t = b ^ c
            mine = allsets.get((a, d), {}).get(t)
            eng = next((s for s in systems.get((a, d), []) if s.t == t), None)
            if mine is not None and b in mine and eng is not None and b in eng.cands:
                sol_ok += 1
            else:
                tally.bad(f"solution a {a:x} d {d:x} t {t:x} b {b:x}: not in the dumped/rebuilt solution sets")
    v = dict(tally.verdicts)
    print(
        f"RESULT n={n} pairs={tally.pairs} systems={tally.systems} verdicts={v} "
        f"consistent_nullity={dict(sorted(tally.nullity.items()))} engine_candidates={tally.candidates} "
        f"mismatches={tally.mismatches}" + (f" solutions_found={sol_ok}/{sol_n}" if args.solutions else "")
    )
    for s in tally.notes:
        print("  MISMATCH", s)
    return 1 if tally.mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
