#!/bin/sh
# after the order-73 batch, one job at a time: nullity scans, engine-vs-scan nullity cross-check, mutant engines
S=${WORK:?set WORK to the scratch directory}
R=$(cd "$(dirname "$0")/../../../.." && pwd)
echo "== corank n=57, all 64 classes $(date +%T)"
$S/bin/corank_scan $S/n57/units/c33_p14 4 all > $S/corank57.txt; tail -1 $S/corank57.txt
# engine nullity (dumped consistent systems) against the scan's nullity of the same pattern
xcheck() {  # <n> <prefix>
  awk '$1=="S" && ($5=="C" || $5=="X") {print $4, $6}' $2.sys | sort -u > $2.tnull
  cut -d' ' -f1 $2.tnull | $S/bin/corank_scan $2 1 - > $2.scan
  sort $2.tnull > $2.a; sort $2.scan > $2.b; join $2.a $2.b > $2.j
  echo "n=$1: $(wc -l < $2.tnull) distinct (pattern, engine nullity) pairs; joined $(wc -l < $2.j); disagreeing with the scan: $(awk '$2!=$3' $2.j | wc -l); max engine nullity $(sort -k2 -n $2.tnull | tail -1)"
}
mkdir -p $S/xc
echo "== cross-check n=57 $(date +%T)"
BEST_QB=6 BEST_CLASS=33 BEST_PIECES=64 BEST_PIECE=14 BEST_DFILE=$S/n57/dlist.bin BEST_DUMP=$S/xc/n57 BEST_DUMP_K=5 BEST_DUMP_SEED=11 \
  $S/bin/best_hkt2_dump_wide 57 4 $S/xc/n57.txt > $S/xc/n57.log 2>&1
xcheck 57 $S/xc/n57
echo "== cross-check n=73 $(date +%T)"
BEST_QB=9 BEST_CLASS=0 BEST_PIECES=542 BEST_PIECE=0 BEST_DFILE=$S/dlist73.bin BEST_DUMP=$S/xc/n73 BEST_DUMP_K=300 BEST_DUMP_SEED=11 \
  $S/bin/best_hkt2_dump_wide 73 4 $S/xc/n73.txt > $S/xc/n73.log 2>&1
xcheck 73 $S/xc/n73
rm -f $S/xc/*.pairs $S/xc/*.sys
mkdir -p $S/mut
for x in mutA mutB; do
  echo "== $x on n=73 class 496 piece 254 $(date +%T)"
  BEST_QB=9 BEST_CLASS=496 BEST_PIECES=542 BEST_PIECE=254 BEST_DFILE=$S/dlist73.bin BEST_DUMP=$S/mut/$x BEST_DUMP_K=0 \
    $S/bin/$x 73 4 $S/mut/$x.txt > $S/mut/$x.log 2>&1
  grep -E 'pairs \(A|DUMP:' $S/mut/$x.log
  $S/bin/pairs_check $S/mut/$x $S/dlist73.bin 4 > $S/mut/$x.pairs_check.log 2>&1
  grep -E 'RESULT|MISSING' $S/mut/$x.pairs_check.log | head -4
  rm -f $S/mut/$x.pairs $S/mut/$x.sys
done
echo "== corank n=73, all 512 classes $(date +%T)"
$S/bin/corank_scan $S/n73/c0_p0 4 all > $S/corank73.txt; tail -1 $S/corank73.txt
echo "POST DONE $(date +%T)"
