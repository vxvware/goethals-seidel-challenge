"""Checks of the order-71 Williamson census run by hkt_census.c through run_census.sh.

    python3 wil71_checks.py logs RUN units.json      every unit of the plan against its log, marker, rows file and summary line;
                                                     writes the counters of the units
    python3 wil71_checks.py account units.json plan.txt recount.txt
                                                     the counters against the recount of wil_recount.c (cover, complement)
    python3 wil71_checks.py draw units.json total.txt
                                                     the units drawn for the second host and the sub-units for the recount
    python3 wil71_checks.py rerun units.json LOG...  logs of the second host against the counters
    python3 wil71_checks.py locate N J P S           the unit of N (J A parts, P B pieces, S slice ranges in every group) in
                                                     which the engine must find each Williamson quadruple of the board
    python3 wil71_checks.py plant-engine SRC DST     a test copy of hkt_census.c that plants solutions
    python3 wil71_checks.py plants N PLANTS ROWS     the rows that copy wrote against the planted quadruples
    python3 wil71_checks.py sub-units FOLDER         the engine's counters in the sub-units against wil_recount.c, and the plants
    python3 wil71_checks.py classes N FILE...        class sets of engine outputs against the board's census at order N

The results for the run of 2026-11-24 to 2026-12-24 are in evidence/census-checks/williamson-n71/."""

import hashlib
import json
import random
import re
import sys
from collections import defaultdict
from datetime import datetime
from itertools import permutations
from math import comb, gcd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def half(n):
    return (n - 1) // 2


def popcount_for(n, s):
    """Ones of a code (bit j - 1 set when x_j = +1, j = 1..(n-1)/2, x_0 = +1) whose row sum is s or -s."""
    return next(p for p in range(half(n) + 1) if abs(4 * p + 2 - n) == abs(s))


def decompositions(n):
    top = range(1, 2 * n, 2)
    return [(a, b, c, d) for a in top if a * a <= 4 * n for b in top if b <= a for c in top if c <= b for d in top
            if d <= c and a * a + b * b + c * c + d * d == 4 * n]


def group_list(n):
    out = []
    for a, b, _, _ in decompositions(n):
        if (a, b) not in out:
            out.append((a, b))
    return out


def read_plan(text):
    plan = {}
    for m in re.finditer(r"^PLAN group=(\d+) s=\((\d+),(\d+)\) .* estpairs=(\S+) aparts=(\d+) bpieces=(\d+) slices=(\d+) units=(\d+)", text, re.M):
        plan[int(m[1])] = {"s": (int(m[2]), int(m[3])), "estpairs": float(m[4]), "J": int(m[5]), "P": int(m[6]), "S": int(m[7]), "units": int(m[8])}
    return plan


# ---------------------------------------------------------------- logs
LOG = [
    r"   known-answer check: 2048 synthetic \(C, D, B\) triples recovered, 0 skipped by the nullity cap",
    r"williamson n=71: 4n = 284, H = 35, 35 folded decimations; 64-bit codes, 128-bit rows, 4 lanes",
    r"   4 decompositions a >= b >= c >= d, 4 \(a, b\) groups \(enumerating positions 0 and 1\)",
    r"   group 0: \(11, 9\) with \(9, 1\)   popcounts 20 15",
    r"   group 1: \(13, 9\) with \(5, 3\)   popcounts 14 15",
    r"   group 2: \(15, 5\) with \(5, 3\)   popcounts 21 16",
    r"   group 3: \(15, 7\) with \(3, 1\)   popcounts 21 19",
    r"   unit: B piece (?P<i>\d+) of (?P<P>\d+), A part (?P<j>\d+) of (?P<J>\d+), slice range (?P<l>\d+) of (?P<S>\d+)",
    r"   cached-path known-answer check: 2048 synthetic \(C, D, B\) triples recovered, 0 skipped by the nullity cap",
    r"   level-test check: 200000 random rows agree with the scalar comparison \(66960 pass\)",
    r"   slice cache: 131072 slices of 2\^18 patterns, 1 null vectors per entry, .*",
    r"   group (?P<g>\d) \((?P<sa>\d+), (?P<sb>\d+)\): B table (?P<b_rows>\d+) of (?P<b_codes>\d+) codes \([\d.]+%\), \d+ MB of rows, index \d+ MB \(16 coarse levels and the row levels\), built in [\d.]+s; A over (?P<a_codes>\d+) codes",
    r"   group (?P<g2>\d) \(\d+, \d+\): (?P<a_rows>\d+) canonical A, (?P<pairs>\d+) pairs, (?P<consistent>\d+) \([\d.]+%\) past the consistency test, (?P<lifts>\d+) lifts, (?P<row_sum>\d+) row-sum matches, (?P<quadruples>\d+) quadruples, (?P<capped>\d+) capped, [\d.]+s",
    r"   group \d: thread-seconds scan (?P<scan_s>[\d.]+), filter (?P<filter_s>[\d.]+), solve (?P<solve_s>[\d.]+), build (?P<build_s>[\d.]+); .*",
    r"   group \d: (?P<patterns>\d+) patterns eliminated \(.*\), (?P<over>\d+) over the stored nullity, \d+ pairs solved off-table during another thread's build, (?P<visits>\d+) A-block visits \([\d.]+ pairs each\), (?P<parity>\d+) consistent pairs dropped by the row-sum parities",
    r"   group \d: coarse filter \(16 levels\) passed (?P<coarse>\d+) rows, [\d.]+ per exact survivor",
    r"   canonical A rows passing the ceiling: (?P<a_rows2>\d+)",
    r"   pairs (?P<pairs2>\d+), past the consistency test (?P<consistent2>\d+), lifts (?P<lifts2>\d+), row-sum matches (?P<row_sum2>\d+), nullity-capped calls (?P<capped2>\d+)",
    r"   largest B table \d+ MB of rows, largest index \d+ MB",
    r"   peak RSS\s+(?P<rss_kb>\d+) kB",
    r"n=71: (?P<found>\d+) quadruples found \((?P<distinct>\d+) distinct\), (?P<classes>\d+) inequivalent classes, [\d.]+s",
    r"UNIT family=wil n=71 group=(?P<g3>\d+) bpiece=(?P<i3>\d+)/(?P<P3>\d+) apart=(?P<j3>\d+)/(?P<J3>\d+) slice=(?P<l3>\d+)/(?P<S3>\d+) pairs=(?P<pairs3>\d+) distinct=(?P<distinct3>\d+) capped=(?P<capped3>\d+) seconds=[\d.]+",
    r"   solutions -> (?:\S*/)?(?:rows-)?(?P<name>g[^/\s]+?)(?:\.rows)?\.txt",
]
KEEP = ("a_rows", "a_codes", "b_rows", "b_codes", "visits", "coarse", "pairs", "consistent", "lifts", "row_sum", "quadruples", "capped", "over", "patterns", "scan_s", "filter_s", "solve_s", "build_s", "rss_kb")
ZERO = ("quadruples", "capped", "over", "parity", "found", "distinct", "classes")


def parse_log(raw, problems, who):
    if b"\0" in raw or not raw.endswith(b"\n"):
        problems.append(f"{who}: NUL bytes or no final newline")
    lines = raw.decode("ascii").splitlines()
    if len(lines) != len(LOG):
        problems.append(f"{who}: {len(lines)} lines, expected {len(LOG)}")
        return None
    f = {}
    for pattern, line in zip(LOG, lines, strict=True):
        m = re.fullmatch(pattern, line)
        if not m:
            problems.append(f"{who}: unexpected line {line!r}")
            return None
        f.update({k: v if k == "name" or "." in v else int(v) for k, v in m.groupdict().items()})
    same = [(k, k + s) for s in "23" for k in ("a_rows", "pairs", "consistent", "lifts", "row_sum", "capped", "g", "i", "P", "j", "J", "l", "S", "distinct") if k + s in f]
    problems += [f"{who}: {a} is {f[a]} and {f[b]}" for a, b in same if f[a] != f[b]]
    problems += [f"{who}: {k} = {f[k]}" for k in ZERO if f[k]]
    unit = f"g{f['g']}-a{f['j']}.{f['J']}-b{f['i']}.{f['P']}-s{f['l']}.{f['S']}"
    if not unit == f["name"] == who:
        problems.append(f"{who}: the log is of unit {unit}, rows file {f['name']}")
    return f


def logs(run, out):
    run, bad = Path(run), []
    plan = read_plan((run / "plan.txt").read_text())
    names = [f"g{g}-a{j}.{p['J']}-b{i}.{p['P']}-s{k}.{p['S']}" for g, p in sorted(plan.items()) for j in range(p["J"]) for i in range(p["P"]) for k in range(p["S"])]
    print(f"{len(names)} units in the plan:", {g: p["units"] for g, p in plan.items()})
    if [p["s"] for _, p in sorted(plan.items())] != group_list(71) or sum(p["units"] for p in plan.values()) != len(names):
        bad.append("the plan has another group list")
    for what, have in (("log", {p.stem for p in run.glob("g*.log")}), ("marker", {p.stem for p in run.glob("g*.done")}), ("rows file", {p.stem[5:] for p in run.glob("rows-g*.txt")})):
        bad += [f"{x}: {what} missing or not in the plan" for x in sorted(have ^ set(names))]
    bad += [f"{p.name} is not empty" for p in run.glob("rows*.txt") if p.stat().st_size]
    summary = {line.split()[0]: line for line in (run / "summary.txt").read_text().splitlines()}
    if list(summary) != names or len((run / "summary.txt").read_text().splitlines()) != len(names):
        bad.append("summary.txt does not list the units once each in plan order")
    rec, before = {}, None
    for name in names:
        raw = (run / f"{name}.log").read_bytes()
        f = parse_log(raw, bad, name)
        if f is None:
            continue
        unit_line = next(x for x in raw.decode().splitlines() if x.startswith("UNIT "))
        m = re.fullmatch(rf"{re.escape(name)} wall=(\d+)s threads=(\d+) {re.escape(unit_line)} (\S+)", summary[name])
        if not m:
            bad.append(f"{name}: the summary line does not carry the UNIT line")
            continue
        end = datetime.fromisoformat(m[3]).timestamp()
        for suffix in ("log", "done"):
            if abs((run / f"{name}.{suffix}").stat().st_mtime - end) > 5:
                bad.append(f"{name}: the .{suffix} file was not written when the unit ended")
        if before and end - int(m[1]) < before - 3:
            bad.append(f"{name}: overlaps the unit before it")
        before = end
        rec[name] = {k: f[k] for k in KEEP} | {"wall_s": int(m[1]), "threads": int(m[2]), "finished": m[3]}
    for g, p in sorted(plan.items()):
        us = {k: v for k, v in rec.items() if k.startswith(f"g{g}-")}
        pieces = defaultdict(set)
        for k, v in us.items():
            pieces[re.search(r"-b(\d+)", k)[1]].add((v["b_rows"], v["b_codes"]))
        if len({(v["a_rows"], v["a_codes"]) for v in us.values()}) != 1 or any(len(x) != 1 for x in pieces.values()):
            bad.append(f"group {g}: A rows or B tables differ between units")
        pairs = sum(v["pairs"] for v in us.values())
        print(f"group {g} {p['s']}: {len(us)} units, {pairs} pairs, plan {p['estpairs']:.4g}, ratio {pairs / p['estpairs']:.4f}, {sum(v['pairs'] == 0 for v in us.values())} units without pairs")
    total = sum(v["pairs"] for v in rec.values())
    if f"pairs {total}, nullity-capped solves 0\ndistinct quadruples 0\n" not in (run / "total.txt").read_text():
        bad.append("total.txt differs from the sum of the logs")
    hours = {k: round(sum(float(v[k + "_s"]) for v in rec.values()) / 3600, 1) for k in ("scan", "filter", "solve", "build")}
    print(f"{total} pairs; thread-hours {hours}, {round(sum(hours.values()))} in all; peak RSS {max(v['rss_kb'] for v in rec.values())} kB")
    Path(out).write_text("{\n" + ",\n".join(f" {json.dumps(k)}: {json.dumps(v)}" for k, v in rec.items()) + "\n}\n")
    return finish(bad)


def finish(bad):
    print("no problem found" if not bad else "PROBLEMS:", *bad, sep="\n")
    return bool(bad)


# ---------------------------------------------------------------- account
def unit_key(name):
    m = re.fullmatch(r"g(\d+)-a(\d+)\.(\d+)-b(\d+)\.(\d+)-s(\d+)\.(\d+)", name)
    return dict(zip(("g", "j", "J", "i", "P", "l", "S"), map(int, m.groups()), strict=True))


def account(units, plan, recount):
    units, plan, text, bad = json.loads(Path(units).read_text()), read_plan(Path(plan).read_text()), Path(recount).read_text(), []
    print("284 as a sum of four odd squares, a >= b >= c >= d:", *decompositions(71))
    rows = {int(m[1]): (int(m[2]), [int(x) for x in m[3].split()]) for m in re.finditer(r"^group (\d+) \(\d+,\d+\): A (\d+), B((?: \d+)+)$", text, re.M)}
    visits = {m[1]: int(m[2]) for m in re.finditer(r"^unit (\S+) visits (\d+)$", text, re.M)}
    full = {(int(m[1]), int(m[2])): int(m[3]) for m in re.finditer(r"^group (\d+) \(\d+,\d+\) piece (\d+)/\d+: \d+ pairs .* pass the filter, (\d+) consistent", text, re.M)}
    if set(visits) != set(units):
        bad.append("the recount lists other units")
    for g, p in sorted(plan.items()):
        a, b = (popcount_for(71, s) for s in p["s"])
        a_rows, b_rows = rows[g]
        us = [(k, unit_key(k), v) for k, v in units.items() if k.startswith(f"g{g}-")]
        for k, u, v in us:
            want = {
                "a_rows": a_rows,
                "a_codes": comb(35, a),
                "b_rows": b_rows[u["i"]],
                "b_codes": comb(35, b) * (u["i"] + 1) // u["P"] - comb(35, b) * u["i"] // u["P"],
                "visits": visits[k],
                # two solutions of a consistent system, one when its pattern is all ones (the last slice)
                "lifts": 2 * v["consistent"] - (full.get((g, u["i"]), 0) if u["l"] == u["S"] - 1 else 0),
            }
            bad += [f"{k}: {x} is {v[x]}, recount {y}" for x, y in want.items() if v[x] != y]
        pairs, cons = (sum(v[x] for _, _, v in us) for x in ("pairs", "consistent"))
        print(f"group {g} {p['s']}: A rows {a_rows}, B rows {sum(b_rows)} in pieces {b_rows}, A-block visits {sum(v['visits'] for _, _, v in us)}: checked in {len(us)} units; pairs {pairs}; consistent {cons}, {(cons - pairs / 2) / (pairs / 4) ** 0.5:+.2f} standard deviations from one half")
    print("lifts short of twice the consistent pairs:", {k: 2 * v["consistent"] - v["lifts"] for k, v in units.items() if v["lifts"] != 2 * v["consistent"]})
    return finish(bad)


# ---------------------------------------------------------------- draws and reruns
def draw(units, total):
    units, seed = json.loads(Path(units).read_text()), hashlib.sha256(Path(total).read_bytes()).hexdigest()
    rng = random.Random(seed)
    for g in range(4):
        print("rerun", rng.choice(sorted(k for k, v in units.items() if k.startswith(f"g{g}-") and 1e9 <= v["pairs"] <= 1.2e11)))
    rng = random.Random(seed + " sub-units")
    for g in range(4):
        for k in rng.sample(sorted(k for k, v in units.items() if k.startswith(f"g{g}-") and v["pairs"] > 1e11), 2):
            u = unit_key(k)
            i = u["i"] * (60 // u["P"]) + rng.randrange(60 // u["P"])
            print(f"sub-unit g{g}-a{rng.randrange(16)}.16-b{i}.60-s{rng.randrange(512 * u['l'] // u['S'] + 1, 512 * (u['l'] + 1) // u['S'])}.512")
    return False


def rerun(units, *paths):
    units, bad, seen, halves = json.loads(Path(units).read_text()), [], [], defaultdict(dict)
    for p in map(Path, paths):
        f = parse_log(p.read_bytes(), bad, p.stem)
        if f is None:
            continue
        u = unit_key(p.stem)
        if p.stem in units:
            seen.append((p.stem, "same split", f))
        else:
            halves[f"g{u['g']}-a{u['j']}.{u['J']}-b{u['i'] // 2}.{u['P'] // 2}-s{u['l']}.{u['S']}"][u["i"] % 2] = f
    add = ("b_rows", "b_codes", "coarse", "pairs", "consistent", "lifts", "row_sum")
    for name, h in halves.items():
        if set(h) != {0, 1}:
            bad.append(f"{name}: one half only")
            continue
        if (h[0]["a_rows"], h[0]["a_codes"]) != (h[1]["a_rows"], h[1]["a_codes"]):
            bad.append(f"{name}: the halves have other A rows")
        seen.append((name, "sum of the two halves of its B piece", {k: h[0][k] + h[1][k] for k in add} | {k: h[0][k] for k in ("a_rows", "a_codes")}))
    for name, how, f in seen:
        keys = ("a_rows", "a_codes", *add, *(("visits",) if how == "same split" else ()))
        diff = [k for k in keys if units[name][k] != f[k]]
        bad += [f"{name}: {k} is {f[k]}, original {units[name][k]}" for k in diff]
        print(f"{name} ({how}):", "equal in" if not diff else "DIFFERENT from", ", ".join(f"{k} {f[k]}" for k in keys))
    return finish(bad)


# ---------------------------------------------------------------- known quadruples
def board_rows(entry, n):
    e = json.loads((ROOT / f"quadruples/{entry}.json").read_text())
    return e.get("rows") or [[-1 if j in set(b) else 1 for j in range(n)] for b in e["blocks"]]


def dec(c, t, n):
    r = 0
    for j in range(1, half(n) + 1):
        if c >> (j - 1) & 1:
            q = j * t % n
            r |= 1 << (min(q, n - q) - 1)
    return r


def rank(c):
    r = i = 0
    for b in range(c.bit_length()):
        if c >> b & 1:
            i += 1
            r += comb(b, i)
    return r


def locate(n, parts, pieces, slices):
    h, units = half(n), [t for t in range(1, half(n) + 1) if gcd(t, n) == 1]
    low = max(min(h, 18), h - 20)
    for path in sorted((ROOT / "quadruples").glob(f"n{n}-*.json")):
        rows = board_rows(path.stem, n)
        if not all(x[j] == x[-j % n] for x in rows for j in range(n)):
            continue
        assert all(sum(x[j] * x[(j + k) % n] for x in rows for j in range(n)) == 0 for k in range(1, n))
        q, met = [sum(1 << (j - 1) for j in range(1, h + 1) if x[j] == x[0]) for x in rows], set()
        for order in permutations(q):
            s = [abs(4 * c.bit_count() + 2 - n) for c in order]
            if s != sorted(s, reverse=True):
                continue
            a = min(dec(order[0], t, n) for t in units)
            for t in (t for t in units if dec(order[0], t, n) == a):
                b = dec(order[1], t, n)
                if (s[0] == s[1] and b < a) or (a, b) in met:
                    continue
                met.add((a, b))
                nb, rb, phi = comb(h, b.bit_count()), rank(b), (a ^ b) >> low
                i = next(i for i in range(pieces) if nb * i // pieces <= rb < nb * (i + 1) // pieces)
                k = next(k for k in range(slices) if (k * 2 ** (h - low)) // slices <= phi < ((k + 1) * 2 ** (h - low)) // slices)
                print(f"{path.stem}: sums {s}, unit g{group_list(n).index((s[0], s[1]))}-a{rank(a) // 4096 % parts}.{parts}-b{i}.{pieces}-s{k}.{slices}")
    return False


# ---------------------------------------------------------------- planted solutions
PLANT = """/* plant test only: lines "codeA codeB codeC codeD" of HKT_PLANTS */
static hw_t (*PLANT)[4]; static int NPLANT;
static void plant_load(void) {
    const char *p = getenv("HKT_PLANTS"); if (!p) return;
    FILE *f = fopen(p, "r"); if (!f) { perror(p); exit(1); }
    PLANT = malloc(sizeof(hw_t) * 4 * 100000); unsigned long long a, b, c, d;
    while (NPLANT < 100000 && fscanf(f, "%llu %llu %llu %llu", &a, &b, &c, &d) == 4) { PLANT[NPLANT][0] = a; PLANT[NPLANT][1] = b; PLANT[NPLANT][2] = c; PLANT[NPLANT][3] = d; NPLANT++; }
    fclose(f); printf("   PLANT TEST: %d planted rows from %s\\n", NPLANT, p);
}
static void plant_shift(hw_t am, int8_t *pafa) {
    for (int i = 0; i < NPLANT; i++) if (PLANT[i][0] == am) {
        int8_t q[3][64]; for (int u = 0; u < 3; u++) paf_mask(sym_mask(PLANT[i][u + 1]), q[u]);
        for (int k = 0; k < H; k++) { int v = -((int)q[0][k] + q[1][k] + q[2][k]); if (v < -127 || v > 127) { fprintf(stderr, "plant out of range\\n"); exit(1); } pafa[k] = (int8_t)v; }
        return;
    }
}

"""


def plant_engine(source, target):
    """After an A row has passed the canonical test and its PSD ceiling, and its level caps are taken from its own PSD, a
    planted row's autocorrelations are replaced by -(PAF_B + PAF_C + PAF_D).  Every later step is the engine's own code."""
    text = Path(source).read_text()
    main = "/* ------------------------------------------------------------------ main */\nint main("
    start = "    double t0 = wnow();\n    tsc_calibrate();"
    row = "                        hw_t raraw; nw_arow(pafa, ta, &raraw);\n                        hw_t wa1 = 0, ta0 = 0;"
    for old, new in ((main, PLANT + main), (start, "    plant_load();\n" + start), (row, "                        if (NPLANT) plant_shift(am, pafa);\n" + row)):
        if text.count(old) != 1:
            raise SystemExit(f"{source} is not the engine this patch was written for")
        text = text.replace(old, new)
    Path(target).write_text(text)
    return False


def sub_units(folder):
    """NAME.recount.txt (wil_recount unit) against NAME.engine.log (the engine on the same sub-unit), and the planted copies."""
    bad, total = [], 0
    for path in sorted(Path(folder).glob("*.recount.txt")):
        name = path.name.removesuffix(".recount.txt")
        want = dict(re.findall(r"(A|B|pairs|consistent|lifts|row-sum|quadruples|visits) (\d+)(?= |$)", path.read_text().splitlines()[0].split(": ", 1)[1]))
        f = parse_log((path.parent / f"{name}.engine.log").read_bytes(), bad, name)
        if f is None:
            continue
        have = {"A": "a_rows", "B": "b_rows", "pairs": "pairs", "consistent": "consistent", "lifts": "lifts", "row-sum": "row_sum", "quadruples": "quadruples", "visits": "visits"}
        diff = [k for k, v in have.items() if int(want[k]) != f[v]]
        bad += [f"{name}: {k} is {want[k]}, engine {f[have[k]]}" for k in diff]
        total += f["pairs"]
        print(f"{name}: {'equal in' if not diff else 'DIFFERENT from'} " + ", ".join(f"{k} {want[k]}" for k in have))
        if plants(71, path.parent / f"{name}.plants.txt", path.parent / f"{name}.found.txt", quiet=True):
            bad.append(f"{name}: the planted quadruples were not recovered")
    print(f"{total} pairs in all")
    return finish(bad)


def plants(n, planted, found, quiet=False):
    """The rows the test copy wrote are the planted quadruples, each once, up to the order of the four rows."""
    want = sorted(tuple(sorted(map(int, line.split()))) for line in Path(planted).read_text().splitlines())
    have = []
    for line in Path(found).read_text().splitlines():
        rows = line.split()
        assert all(len(x) == n and all(x[j] == x[-j % n] for j in range(n)) for x in rows)
        have.append(tuple(sorted(sum(1 << (j - 1) for j in range(1, half(n) + 1) if x[j] == x[0]) for x in rows)))
    print(f"{Path(found).name}: {len(have)} rows, {len(want)} planted, {len(set(have) & set(want))} recovered")
    bad = [] if sorted(have) == want else [f"{found}: the rows are not the planted quadruples"]
    return bool(bad) if quiet else finish(bad)


# ---------------------------------------------------------------- class sets
def classes(n, *paths):
    sys.path.insert(0, str(ROOT))
    from verify.equivalence import canonical
    from verify.gs_verify import memberships, validate_rows

    def second_form(rows):
        """Least sorted quadruple over the multipliers, each row shifted to its symmetric position and negated to x_0 = +1."""
        norm = []
        for r in rows:
            s = next(s for s in range(n) if all(r[(s + j) % n] == r[(s - j) % n] for j in range(n)))
            norm.append([r[(s + j) % n] * r[s] for j in range(n)])
        return min(tuple(sorted(tuple(r[j * t % n] for j in range(n)) for r in norm)) for t in range(1, n) if gcd(t, n) == 1)

    entry, bad = json.loads((ROOT / f"census/williamson-n{n}.json").read_text()), []
    board = [board_rows(q, n) for q in entry["representatives"]]
    want = {canonical(validate_rows(r, n)) for r in board}, {second_form(r) for r in board}
    for p in map(Path, paths):
        quads = [[[1 if c == "+" else -1 for c in w] for w in line.split()] for line in p.read_text().splitlines() if line[:1] in ("+", "-")]
        for q in quads:
            assert "williamson" in memberships(validate_rows(q, n)) and all(x[j] == x[-j % n] for x in q for j in range(n))
            assert all(sum(x[j] * x[(j + k) % n] for x in q for j in range(n)) == 0 for k in range(1, n))
        have = {canonical(validate_rows(q, n)) for q in quads}, {second_form(q) for q in quads}
        equal = have == want and len(have[0]) == len(have[1]) == entry["claimed_count"]
        bad += [] if equal else [f"{p}: another class set"]
        print(f"n={n} {p.name}: {len(quads)} rows, {len(have[0])} classes, board {entry['claimed_count']}: {'equal class sets' if equal else 'DIFFERENT'}")
    return finish(bad)


if __name__ == "__main__":
    modes = {"logs": logs, "account": account, "draw": draw, "rerun": rerun, "plant-engine": plant_engine, "sub-units": sub_units}
    mode, args = sys.argv[1], sys.argv[2:]
    if mode in modes:
        sys.exit(modes[mode](*args))
    if mode == "locate":
        sys.exit(locate(*map(int, args)))
    if mode == "plants":
        sys.exit(plants(int(args[0]), *args[1:]))
    if mode == "classes":
        sys.exit(classes(int(args[0]), *args[1:]))
    sys.exit(__doc__)
