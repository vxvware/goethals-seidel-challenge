#!/bin/sh
# gen_r5.sh: one pool-generation job for round 2 of the order 356 follow-up search.
# usage: gen_r5.sh PLAN THREADS BLOCK SEED SECONDS   (run where pgu, dedup and the plan are)
# First a 10-second self-test whose rows dedup must all accept, then SECONDS of generation into hits_BLOCK.txt.
cd "$(dirname "$0")" || exit 1
P=$1; T=$2; b=$3; s=$4; sec=$5; export OMP_NUM_THREADS=$T
log() { echo "$(date '+%F %T') $*" >> gen_$b.log; }
rm -f selftest_$b.txt gen_$b.done
timeout 10 nice -n 19 ./pgu $P $b selftest_$b.txt 0 $((s + 500)) 2000000000 > /dev/null 2>&1
truncate -s $(( $(stat -c %s selftest_$b.txt) / 90 * 90 )) selftest_$b.txt
./dedup $P $b 100000000 < selftest_$b.txt > /dev/null 2> selftest_$b.dedup
log "block $b self-test: $(head -1 selftest_$b.dedup | cut -c1-120)"
log "block $b: generating for $sec s on $T threads, seed $s, plan $P"
timeout $sec nice -n 19 ./pgu $P $b hits_$b.txt 0 $s 2000000000 >> pgu_$b.log 2>&1
truncate -s $(( $(stat -c %s hits_$b.txt) / 90 * 90 )) hits_$b.txt
log "block $b: $(( $(stat -c %s hits_$b.txt) / 90 )) hits"
touch gen_$b.done
