#!/bin/sh
# Round 6, first sequence a, rows 7, 9, 15: join (plan with windows widened to their union over each H-orbit, see union_plan.py) the three deduplicated pools. Solution lines go to join.out as they are found.
cd "$(dirname "$0")" || exit 1
date "+%F %T join start" > join.log
OMP_NUM_THREADS=16 nice -n 19 ./tj7f plan_a_7_9_15_u.txt A0.txt A1.txt A2.txt > join.out 2>> join.log
echo "exit $?" >> join.log; date "+%F %T join end" >> join.log; touch join.done
