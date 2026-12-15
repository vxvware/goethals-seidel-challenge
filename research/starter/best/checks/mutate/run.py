"""Mutation test of the checks around best_hkt2.c (order-73 best census).

Usage (from anywhere):
    python3 run.py prepare               # write every mutant and its diff, check that it applies
    python3 run.py run [mid ...]         # run the battery (all mutants without a result if none given)
    python3 run.py report                # print the result table (markdown)

Environment: MUT_WORK (scratch root, default /tmp/best-mutation),
MUT_THREADS (default 4), MUT_UNIT_CLASS (85), MUT_UNIT_PIECE (271),
MUT_PLANT_CLASSES (comma list, default 0,85,511), MUT_PLANTS (40).

Battery for each mutant, one process at a time:
  SC  startup self-checks: a die() before the consistency-table line of a run
      (stage_init, fast_init, solve_selfcheck, dec_init, class_init, arec_init,
      cc_index_init) in any run of the mutant;
  SO  small-order control: default and -DWIDE builds at n = 3, 7, 13, 21, 31,
      43 must exit 0, report no capped system, write valid quadruples only,
      and give 1, 2, 2, 7, 2, 5 equiv-v1 classes (classes.py);
  PL  plants: best_plant.c (compiled -DWIDE against the mutant) at n = 73,
      BEST_QB 9, MUT_PLANTS plants in each of MUT_PLANT_CLASSES, all recovered;
  CV  coverage/accounting at n = 73: one unit BEST_QB=9 BEST_CLASS=b
      BEST_PIECES=542 BEST_PIECE=i with the D list enumerated by the mutant;
      the logged D counts (row sum, ceiling, orbit minima, R6) must equal
      best_cover's (coverage.txt), the logged A rows of the piece must equal
      piece_cover's, pairs past the index must not exceed the predicted
      covered pairs of the unit, and the capped count must be 0.
  REF (information only) the unit counters and the small-order output files
      equal those of the unmutated engine.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from mutants import MUTANTS, Mutant

HERE = Path(__file__).resolve().parent
BEST = HERE.parent.parent
REPO = BEST.parent.parent.parent
EVID = REPO / "evidence" / "census-units" / "best-n73"
WORK = Path(os.environ.get("MUT_WORK", "/tmp/best-mutation"))
THREADS = int(os.environ.get("MUT_THREADS", "4"))
UCLASS = int(os.environ.get("MUT_UNIT_CLASS", "85"))
UPIECE = int(os.environ.get("MUT_UNIT_PIECE", "271"))
PCLASSES = [int(x) for x in os.environ.get("MUT_PLANT_CLASSES", "0,85,511").split(",")]
NPLANT = int(os.environ.get("MUT_PLANTS", "40"))
SMALL = {3: 1, 7: 2, 13: 2, 21: 7, 31: 2, 43: 5}
CFLAGS = ["-O3", "-march=native", "-fopenmp"]


def apply(src: str, m: Mutant) -> str:
    out = src
    for old, new in m.edits:
        if old.startswith("ALL:"):
            old = old[4:]
            if out.count(old) < 1:
                raise ValueError(f"{m.mid}: edit not found: {old[:60]!r}")
            out = out.replace(old, new)
        else:
            c = out.count(old)
            if c != 1:
                raise ValueError(f"{m.mid}: edit occurs {c} times: {old[:60]!r}")
            out = out.replace(old, new)
    return out


def mdir(mid: str) -> Path:
    return WORK / "m" / mid


def prepare(m: Mutant, src: str) -> Path:
    d = mdir(m.mid)
    d.mkdir(parents=True, exist_ok=True)
    text = src if m.mid == "M00_reference" else apply(src, m)
    (d / "best_hkt2.c").write_text(text)
    shutil.copy(BEST / "best_plant.c", d / "best_plant.c")
    diff = "".join(difflib.unified_diff(src.splitlines(True), text.splitlines(True), "best_hkt2.c", f"best_hkt2.c ({m.mid})"))
    (d / "mutant.diff").write_text(diff)
    return d


def sh(cmd: list[str], cwd: Path, env: dict[str, str] | None = None, timeout: int = 600) -> tuple[int, str, str]:
    e = dict(os.environ)
    e["OMP_NUM_THREADS"] = str(THREADS)
    if env:
        e.update(env)
    try:
        p = subprocess.run(cmd, cwd=cwd, env=e, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as x:
        so = x.stdout.decode() if isinstance(x.stdout, bytes) else (x.stdout or "")
        return -999, so, "TIMEOUT"


def die_of(err: str) -> str:
    m = re.search(r"best_hkt2: n=\d+: (.*)", err)
    return m.group(1).strip() if m else ""


def classes(path: Path) -> tuple[int, bool, int]:
    """quadruples, all valid, classes (classes.py logic)."""
    sys.path.insert(0, str(HERE))
    import classes as C  # noqa: PLC0415

    q = C.load(str(path))
    return len(q), all(C.check(x) for x in q), len({C.canon(x) for x in q})


def coverage_expect() -> dict[str, Any]:
    cov = (EVID / "coverage.txt").read_text()
    g = lambda k: int(re.search(rf"^{k} (\d+)$", cov, re.M).group(1))  # noqa: E731
    dlab = {int(a): int(b) for a, b in re.findall(r"^dlabel (\d+) (\d+)$", cov, re.M)}
    pc = WORK / "piece_cover.txt"
    if not pc.exists():
        b = WORK / "piece_cover"
        subprocess.run(["gcc", *CFLAGS, str(HERE / "piece_cover.c"), "-lm", "-o", str(b)], check=True)
        r = subprocess.run([str(b), "73", "9", str(THREADS), "542", str(UPIECE)], capture_output=True, text=True, check=True)
        pc.write_text(r.stdout)
    pt = pc.read_text()
    plab = {int(a): int(b) for a, b in re.findall(r"^plabel (\d+) (\d+)$", pt, re.M)}
    prow = int(re.search(r"rows (\d+)", pt).group(1))
    acc = sum(dlab[l] * plab.get(l ^ UCLASS, 0) for l in dlab)
    return {
        "d_adm": g("D with the row sum"), "d_ceil": g("D under the ceiling"), "d_kept": g("D orbit minima"),
        "d_sig": g("D with the signature"), "piece_rows": prow, "accounted": acc,
    }


def parse_unit(out: str) -> dict[str, Any]:
    r: dict[str, Any] = {}
    m = re.search(r"D rows: (\d+) with the row sum, (\d+) under the ceiling, (\d+) kept", out)
    if m:
        r["d_adm"], r["d_ceil"], r["d_kept"] = map(int, m.groups())
    m = re.search(r"\(R6\): (\d+) of", out)
    if m:
        r["d_sig"] = int(m.group(1))
    m = re.search(rf"A piece {UPIECE + 1} of 542: (\d+) rows", out)
    if m:
        r["piece_rows"] = int(m.group(1))
    m = re.search(r"past the index: (\d+), past the \d+-level test: (\d+)", out)
    if m:
        r["pairs0"], r["pairs"] = map(int, m.groups())
    m = re.search(r"patterns (\d+), past the consistency table (\d+) .*consistent systems (\d+) .*candidates verified (\d+)", out)
    if m:
        r["tc"], r["ccpass"], r["cons"], r["cands"] = map(int, m.groups())
    m = re.search(r"nullity-capped systems: (\d+)", out)
    if m:
        r["capped"] = int(m.group(1))
    m = re.search(r"n=73: (\d+) solutions written", out)
    if m:
        r["found"] = int(m.group(1))
    return r


def battery(m: Mutant, src: str, skip_unit: bool = False) -> dict[str, Any]:
    d = prepare(m, src)
    res: dict[str, Any] = {"mid": m.mid, "target": m.target, "intent": m.intent, "dies": []}
    for name, extra, file in (("e_def", [], "best_hkt2.c"), ("e_wide", ["-DWIDE"], "best_hkt2.c"), ("plant", ["-DWIDE"], "best_plant.c")):
        p = subprocess.run(["gcc", *CFLAGS, *extra, file, "-lm", "-o", name], cwd=d, capture_output=True, text=True)
        if p.returncode:
            res["compile_error"] = p.stderr[-2000:]
            return res
    sc = False
    # small orders
    so: dict[str, Any] = {}
    so_ok = True
    for b in ("e_def", "e_wide"):
        for n, want in SMALL.items():
            outf = d / f"{b}_{n}.txt"
            rc, out, err = sh([f"./{b}", str(n), str(THREADS), outf.name], d, timeout=300)
            (d / f"{b}_{n}.log").write_text(out + "\n--stderr--\n" + err)
            ent: dict[str, Any] = {"rc": rc}
            if die_of(err):
                ent["die"] = die_of(err)
                res["dies"].append(f"{b} n={n}: {ent['die']}")
                if "consistency table:" not in out and "no consistency table" not in out:
                    sc = True
            cap = re.search(r"nullity-capped systems: (\d+)", out)
            ent["capped"] = int(cap.group(1)) if cap else None
            if rc == 0 and outf.exists():
                nq, valid, ncls = classes(outf)
                ent.update(quads=nq, valid=valid, classes=ncls)
            ok = rc == 0 and ent.get("valid") and ent.get("classes") == want and ent.get("capped") == 0
            ent["ok"] = bool(ok)
            so_ok &= bool(ok)
            so[f"{b}:{n}"] = ent
    res["so"] = so
    res["SO_caught"] = not so_ok
    # plants
    pl_ok = True
    pl: dict[str, Any] = {}
    for c in PCLASSES:
        rc, out, err = sh(["./plant", "73", "9", str(THREADS), str(c), str(c), str(NPLANT)], d, timeout=900)
        (d / f"plant_{c}.log").write_text(out + "\n--stderr--\n" + err)
        m2 = re.search(r"total planted (\d+) recovered (\d+)", out)
        ent = {"rc": rc, "planted": int(m2.group(1)) if m2 else None, "recovered": int(m2.group(2)) if m2 else None}
        mc = re.search(r"capped (\d+) t0", out)
        ent["capped"] = int(mc.group(1)) if mc else None
        if die_of(err):
            ent["die"] = die_of(err)
            res["dies"].append(f"plant class {c}: {ent['die']}")
            if "form 0 psi" not in out:
                sc = True
        ok = rc == 0 and ent["planted"] is not None and ent["planted"] == ent["recovered"] and ent["capped"] == 0
        ent["ok"] = ok
        pl_ok &= ok
        pl[str(c)] = ent
    res["pl"] = pl
    res["PL_caught"] = not pl_ok
    # unit at 73
    if not skip_unit:
        dfile = d / "dlist.bin"   # not written (no BEST_DFILE): the D list is enumerated in memory
        env = {"BEST_QB": "9", "BEST_CLASS": str(UCLASS), "BEST_PIECES": "542", "BEST_PIECE": str(UPIECE),
               "BEST_MEM_MB": "500"}
        rc, out, err = sh(["./e_wide", "73", str(THREADS), "unit73.txt"], d, env=env, timeout=2400)
        (d / "unit73.log").write_text(out + "\n--stderr--\n" + err)
        u = parse_unit(out)
        u["rc"] = rc
        if dfile.exists():
            u["dlist_sha_ok"] = subprocess.run(["sha256sum", str(dfile)], capture_output=True, text=True).stdout.split()[0] == json.loads((EVID / "units.json").read_text())["dlist_sha256"]
            dfile.unlink()
        if die_of(err):
            u["die"] = die_of(err)
            res["dies"].append(f"unit73: {u['die']}")
            if "consistency table:" not in out:
                sc = True
        exp = coverage_expect()
        bad = []
        if rc != 0:
            bad.append("TIMEOUT" if rc == -999 else f"rc={rc}")
        for k in ("d_adm", "d_ceil", "d_kept", "d_sig", "piece_rows"):
            if k in u and u[k] != exp[k]:
                bad.append(f"{k} {u[k]} != {exp[k]}")
            elif k not in u and rc == 0:
                bad.append(f"{k} missing")
        if u.get("pairs0", 0) > exp["accounted"]:
            bad.append(f"pairs0 {u['pairs0']} > accounted {exp['accounted']}")
        if u.get("capped", 0) != 0:
            bad.append(f"capped {u['capped']}")
        u["cv_fail"] = bad
        res["unit"] = u
        res["CV_caught"] = bool(bad)
    res["SC_caught"] = sc
    # reference comparison (information only)
    ref = mdir("M00_reference")
    if m.mid != "M00_reference" and ref.exists():
        same = True
        for b in ("e_def", "e_wide"):
            for n in SMALL:
                a, r = d / f"{b}_{n}.txt", ref / f"{b}_{n}.txt"
                if not a.exists() or sorted(a.read_text().split("\n")) != sorted(r.read_text().split("\n")):
                    same = False
        rj = WORK / "results" / "M00_reference.json"
        if "unit" in res and rj.exists():
            ru = json.loads(rj.read_text())["unit"]
            for k in ("d_adm", "d_ceil", "d_kept", "d_sig", "piece_rows", "pairs", "tc", "ccpass", "cons", "cands", "found", "capped"):
                if res["unit"].get(k) != ru.get(k):
                    same = False
        res["REF_same"] = same
    return res


REFERENCE = Mutant("M00_reference", "-", "unmutated engine", [])


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    src = (BEST / "best_hkt2.c").read_text()
    (WORK / "results").mkdir(parents=True, exist_ok=True)
    allm = [REFERENCE, *MUTANTS]
    if cmd == "prepare":
        for m in allm:
            prepare(m, src)
            print(m.mid, "ok")
    elif cmd == "run":
        want = set(sys.argv[2:])
        for m in allm:
            if want and m.mid not in want:
                continue
            rf = WORK / "results" / f"{m.mid}.json"
            if rf.exists() and not want:
                continue
            res = battery(m, src)
            rf.write_text(json.dumps(res, indent=1))
            print(m.mid, "SC", res.get("SC_caught"), "SO", res.get("SO_caught"), "PL", res.get("PL_caught"), "CV", res.get("CV_caught"),
                  "REF_same", res.get("REF_same"), flush=True)
    elif cmd == "report":
        print("| mutant | target | intent | SC | SO | PL | CV | same as ref | notes |")
        print("|---|---|---|---|---|---|---|---|---|")
        for m in allm:
            rf = WORK / "results" / f"{m.mid}.json"
            if not rf.exists():
                continue
            r = json.loads(rf.read_text())
            f = lambda k: "x" if r.get(k) else "."  # noqa: E731
            notes = "; ".join(sorted(set(r.get("dies", []))))[:160]
            if r.get("unit", {}).get("cv_fail"):
                notes = (notes + " | CV: " + ", ".join(r["unit"]["cv_fail"]))[:300]
            print(f"| {m.mid} | {m.target} | {m.intent} | {f('SC_caught')} | {f('SO_caught')} | {f('PL_caught')} | {f('CV_caught')} | {r.get('REF_same', '-')} | {notes} |")


if __name__ == "__main__":
    main()
