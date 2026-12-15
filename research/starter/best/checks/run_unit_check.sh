#!/bin/sh
# One (class, piece) unit of a best_hkt2 census through both cross-checks.
#
#   usage: sh run_unit_check.sh <n> <qb> <pieces> <class> <piece> <K> <seed> <dlist.bin> <outdir> <threads> [solutions]
#   env:   BIN=dir with best_hkt2_wide, best_hkt2_dump_wide, pairs_check (default <outdir>/../bin)
#          SKIP_PINNED=1 to skip the run of the pinned engine (and the counter diff)
#
# Runs the pinned engine and the dumping engine on the unit, requires their
# solution files and counter lines to agree, then runs pairs_check (every pair
# passing the exact spectral test is among the engine's pairs) and
# systems_check (the sampled stage-1/stage-2 systems agree with an independent
# solve).  [solutions]: engine output lines whose systems are dumped as well
# (BEST_DUMP_FORCE) and must be found by both checks.  Dump files are removed
# at the end; the logs and RESULT lines stay in <outdir>/<unit>.*.
set -u
N=$1; QB=$2; P=$3; C=$4; I=$5; K=$6; SEED=$7; DL=$8; OUT=$9; TH=${10}; SOL=${11:-}
HERE=$(cd "$(dirname "$0")" && pwd)
BIN=${BIN:-$OUT/../bin}
U=$OUT/c${C}_p$I
mkdir -p "$OUT"
export BEST_QB=$QB BEST_CLASS=$C BEST_PIECES=$P BEST_PIECE=$I BEST_DFILE=$DL
counters() { grep -E '^   (D rows|A rows under|pairs \(A|patterns|nullity-capped)|solutions written' "$1" | sed 's/, [0-9.]*s$//'; }
if [ -z "${SKIP_PINNED:-}" ]; then
    "$BIN/best_hkt2_wide" "$N" "$TH" "$U.pinned.txt" > "$U.pinned.log" 2>&1 || { echo "pinned run failed"; exit 1; }
fi
if [ -n "$SOL" ]; then
    (cd "$HERE/../../../.." && uv run python research/starter/best/checks/systems_check.py "$U.force" --force-from "$SOL") || exit 1
    export BEST_DUMP_FORCE="$U.force"
fi
BEST_DUMP=$U BEST_DUMP_K=$K BEST_DUMP_SEED=$SEED \
    "$BIN/best_hkt2_dump_wide" "$N" "$TH" "$U.dump.txt" > "$U.dump.log" 2>&1 || { echo "dump run failed"; exit 1; }
if [ -z "${SKIP_PINNED:-}" ]; then
    if cmp -s "$U.pinned.txt" "$U.dump.txt" && [ "$(counters "$U.pinned.log")" = "$(counters "$U.dump.log")" ]; then
        echo "COUNTERS identical: $(counters "$U.dump.log" | grep -E 'pairs \(A|patterns' | tr -s ' ' | tr '\n' ' ')"
    else
        echo "COUNTERS DIFFER"; diff "$U.pinned.log" "$U.dump.log"; exit 1
    fi
fi
"$BIN/pairs_check" "$U" "$DL" "$TH" ${SOL:+"$SOL"} > "$U.pairs_check.log" 2>&1; rp=$?
grep -E 'RESULT|MISSING|SOLUTION|solutions whose' "$U.pairs_check.log"
(cd "$HERE/../../../.." && uv run python research/starter/best/checks/systems_check.py "$U" ${SOL:+--solutions "$SOL"}) > "$U.systems_check.log" 2>&1; rs=$?
cat "$U.systems_check.log"
rm -f "$U.pairs" "$U.sys"
[ $rp -eq 0 ] && [ $rs -eq 0 ]
