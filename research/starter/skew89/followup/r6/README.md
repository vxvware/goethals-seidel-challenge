# Second follow-up round of the order-89 skew pool join

The second follow-up round, run in directories named r6, ran two searches with the programs of research/starter/skew89/, from 2026-12-29 to 2026-12-30 (times are EST), on three machines: machine 1 is the run host of the November rounds, and machines 2 and 3 built the same sources with GCC 16.2.1. The binary checksums are in the run record.

| first block | row sums of B, C, D | plan | result |
| --- | --- | --- | --- |
| a', -1 exactly on the cyclotomic classes C_4, C_5, C_6, C_7 of order 8 modulo 89 | 3, 11, 15 | plan_ap_3_11_15.txt | 28 quadruples, evidence/participants/pool-join/skew-89-a-prime-r6.txt |
| a, the first block of the November rounds | 7, 9, 15 | plan_a_7_9_15.txt | no solution |

The pools are samples from a randomized generator, not enumerations: 28 is a lower bound on the number of such quadruples, and the empty result does not show that none exists.

## Files

| file | role |
| --- | --- |
| replan_gen.py | chooses three consecutive admissible values per window so that the window centers of each block sum to the block's exact autocorrelation sum (r^2 - 89)/2 |
| union_plan.py | widens each window to its union over the orbit of its lag under H. The join expands every row over H and needs windows that are constant on these orbits |
| plan_ap_3_11_15.txt, plan_a_7_9_15.txt | the generation plans |
| plan_ap_3_11_15_u.txt, plan_a_7_9_15_u.txt | the join plans, from union_plan.py |
| gen_r5.sh | one generation job: a 10-second self-test whose rows dedup must all accept, then the given number of seconds of pgu |
| dedup_r6.sh | dedup of the three pools of one search. Block 0 also takes hits_0_arch.txt, the rows machine 2 generated |
| join_r6_m1.sh, join_q_m1.sh | the a' join on machine 1: slices of join level 0, then sub-slices from its queue |
| join_r6_m2.sh | sub-slices of slice 1,0 on machine 2, from its queue |
| join_q_m3.sh | sub-slices of slice 1,0 on machine 3, from its queue, after the a join |
| join_r6_a_m3.sh | the a join on machine 3 |

gen_r5.sh was written for this round, and the r5 in its name does not mark a separate round. Sub-slices were moved between the queues while the joins ran, so the record, not the scripts, says which machine ran which piece. Sub-slice 1,0,2,1 ran under a second copy of join_q_m1.sh on machine 1, started while the first copy's sub-slice was finishing.

## The a search with row sums 7, 9, 15

Machine 3 generated the pools with gen_r5.sh from 11:09 to 16:15 on 2026-12-29 (18311 s per job): 48454624, 47843152, and 32812016 hits on 5, 6, and 3 threads, with seeds 9972000, 9972001, and 9972002. dedup_r6.sh kept 46244710, 45344810, and 30600414 classes, and no row fell outside the windows. join_r6_a_m3.sh joined them under plan_a_7_9_15_u.txt on 16 threads from 16:26 on 2026-12-29 to 07:30 on 2026-12-30 and finished: "n=89: 0 solution orbits (of 11), 1.51e+10 nodes, 54239.5 s on 16 threads".

A first join under the generation plan plan_a_7_9_15.txt, at 16:22, skipped almost every row (pool 2 kept 412066 of 30600414), because the join reads each class as one of its images under H and most images fall outside windows that are not constant on the orbits of H. It reported 0 solution orbits in 1 node and 7.7 s and was replaced by the join above.
