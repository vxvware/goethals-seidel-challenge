#!/bin/sh
# Round 6, first sequence a-prime, rows 3, 11, 15: sub-slices of level-0 slice 1,0 (SLICE=1,0,vb,vc SLEV=0,2) on bos-game,
# started once its own a join has finished (~/r6/join.done). Takes the next line of queue.txt until the file is empty, so
# lines can be moved between machines between sub-slices.
cd "$(dirname "$0")" || exit 1
while [ ! -f ../r6/join.done ] || [ ! -f A2.txt ]; do sleep 60; done
P=plan_ap_3_11_15_u.txt
while :; do
  s=$(head -1 queue.txt 2>/dev/null); [ -n "$s" ] || break
  sed -i 1d queue.txt
  t=$(echo $s | tr , _)
  date "+%F %T subslice 1,0,$s start" >> join.log
  OMP_NUM_THREADS=16 SLICE=1,0,$s SLEV=0,2 nice -n 19 ./tj7f $P A0.txt A1.txt A2.txt > join_s1_0_$t.out 2> join_s1_0_$t.err
  echo "subslice 1,0,$s exit $?" >> join.log; date "+%F %T subslice 1,0,$s end" >> join.log; touch join_s1_0_$t.done
done
touch join.done
