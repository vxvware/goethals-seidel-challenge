#!/bin/sh
# Round 1 of the order 356 follow-up: merge block 0, then join the three pools of plan r4_ap (first sequence a-prime, rows 7, 9, 15).
cd ~/skew89/r4 || exit 1
cat A0_bos.txt A0_arch.txt | nice -n 19 ./dedup r4_ap.txt 0 60000000 > A0.txt 2> A0.dedup || exit 1
date "+%F %T join start" > join.log
OMP_NUM_THREADS=16 RED=1 nice -n 19 ./tj7f r4_ap.txt A0.txt A1.txt A2.txt > join.out 2>> join.log
echo "exit $?" >> join.log; date "+%F %T join end" >> join.log; touch join.done
