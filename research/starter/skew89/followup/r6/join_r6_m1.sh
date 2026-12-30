#!/bin/sh
# Round 6, first sequence a-prime, rows 3, 11, 15: join in slices of join level 0 (SLEV=0), since the whole join needs about 26 GB.
# Plan with windows widened to their union over each H-orbit (union_plan.py). The slices with pool-1 digit 1 or 2 hold under 1% of
# pool 1 and are small; slice 2,0 is about half of the work; slice 1,0 runs on other machines in sub-slices of level 2 (SLEV=0,2).
cd "$(dirname "$0")" || exit 1
P=plan_ap_3_11_15_u.txt
for s in 0,1 1,1 2,1 0,2 1,2 2,0; do
  t=$(echo $s | tr , _)
  date "+%F %T slice $s start" >> join.log
  OMP_NUM_THREADS=16 SLICE=$s SLEV=0 nice -n 19 ./tj7f $P A0.txt A1.txt A2.txt > join_s$t.out 2> join_s$t.err
  echo "slice $s exit $?" >> join.log; date "+%F %T slice $s end" >> join.log; touch join_s$t.done
done
touch join.done
