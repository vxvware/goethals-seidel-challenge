#!/bin/sh
# gen_r4.sh: pool generation for the order 356 follow-up search, plan r4_ap.txt (A = a', row sums 7, 9, 15).
# usage: gen_r4.sh THREADS BLOCK SEED SECONDS [BLOCK SEED SECONDS ...]   (run where pgu, dedup and the plan are)
# Each job first runs a 10-second self-test whose rows dedup must all accept, then generates for SECONDS.
cd "$(dirname "$0")" || exit 1
P=r4_ap.txt; T=$1; shift; export OMP_NUM_THREADS=$T
log() { echo "$(date '+%F %T') $*" >> gen.log; }
while [ $# -ge 3 ]; do
  b=$1; s=$2; sec=$3; shift 3
  rm -f selftest_$b.txt
  timeout 10 nice -n 19 ./pgu $P $b selftest_$b.txt 0 $((s + 500)) 2000000000 > /dev/null 2>&1
  truncate -s $(( $(stat -c %s selftest_$b.txt) / 90 * 90 )) selftest_$b.txt
  ./dedup $P $b 100000000 < selftest_$b.txt > /dev/null 2> selftest_$b.dedup
  log "block $b self-test: $(head -1 selftest_$b.dedup | cut -c1-120)"
  log "block $b: generating for $sec s on $T threads, seed $s"
  timeout $sec nice -n 19 ./pgu $P $b hits_$b.txt 0 $s 2000000000 >> pgu_$b.log 2>&1
  truncate -s $(( $(stat -c %s hits_$b.txt) / 90 * 90 )) hits_$b.txt
  log "block $b: $(( $(stat -c %s hits_$b.txt) / 90 )) hits"
done
log "generation finished"; touch gen.done
