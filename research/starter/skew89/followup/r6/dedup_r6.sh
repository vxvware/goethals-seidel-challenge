#!/bin/sh
# dedup_r6.sh PLAN: reduce each pool of round 6 to one row per autocorrelation class modulo the multiplier group.
# Block 0 also takes hits_0_arch.txt when that file exists (the a' block 0 rows generated on a second machine).
# max_classes is the row count of the input, so no class is dropped. Writes A0.txt, A1.txt, A2.txt and dedup.log.
cd "$(dirname "$0")" || exit 1
P=$1
red() {
  b=$1; shift
  rows=$(cat "$@" | wc -l)
  cat "$@" | nice -n 19 ./dedup $P $b $rows > A$b.txt 2> A$b.dedup
  echo "$(date '+%F %T') block $b ($*): $(head -1 A$b.dedup)" >> dedup.log
}
if [ -f hits_0_arch.txt ]; then red 0 hits_0.txt hits_0_arch.txt & else red 0 hits_0.txt & fi
red 1 hits_1.txt &
red 2 hits_2.txt &
wait
echo "$(date '+%F %T') dedup finished" >> dedup.log; touch dedup.done
