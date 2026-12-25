# Checks of the Williamson census at order 71

The engine williamson-hkt-v4 (research/starter/hkt/hkt_census.c with research/starter/kkss/hkt_solve64.h) ran at n = 71 through research/starter/hkt/run_census.sh on the host bos-game, in 157 units on 16 threads, from 2026-11-24 to 2026-12-24. No unit found a quadruple, and no linear system was skipped. This folder holds the counters of the units and the checks made on 2026-12-24 and 2026-12-25. The programs are in research/starter/hkt/checks/. wil_recount.c is written from the definitions and shares no code with the engine. wil71_checks.py reads logs and compares counters.

## What the units cover

A Williamson quadruple of order 71 is four symmetric rows a, b, c, d of 71 signs whose periodic autocorrelations add up to 0 at every nonzero shift. Its row sums are odd, and their squares add up to 4 × 71 = 284. Negating a row, reordering the rows, and moving position j to tj modulo 71 in all four rows, for one t prime to 71, give a quadruple again. The search therefore takes every first entry to be +1, takes a and b to be the rows with the two largest absolute row sums, and takes a to be the least of its images under the moves from j to tj, at most 35 for a symmetric row.

284 is a sum of four odd squares in four ways: 11² + 9² + 9² + 1², 13² + 9² + 5² + 3², 15² + 5² + 5² + 3², and 15² + 7² + 3² + 1². Their two largest numbers differ, so they are the four groups of the run. A symmetric row with first entry +1 has sum 4p − 69, where p is the number of entries +1 among positions 1 to 35, so the absolute row sum fixes p.

A row is stored as a code of 35 bits. The entries of a quadruple satisfy a_j b_j c_j d_j = −1 at every position j other than 0, so a and b determine the set of positions with c_j = d_j, the pattern of the pair. A unit is a group, a range of the codes of b in increasing order, and a range of the 17 leading bits of the pattern. The groups have 5, 5, 5, and 6 ranges of codes and 8, 7, 8, and 7 ranges of leading bits. Every range runs over consecutive values, and each starts where the one before it ends, so every pair (a, b) belongs to one unit. In a unit the engine keeps the pairs whose power spectra add up to at most 284 at every frequency, compared on 256 levels, solves a linear system over the field of two elements for c and d, and tests every solution in integers.

No system can have more than one free variable at this order. Let X and T be the polynomials over the field of two elements that mark the positions with c_j = −1 and with c_j = d_j. The system says X² + TX = R modulo z⁷¹ − 1 for a known R. The order of 2 modulo 71 is 35, so evaluation at a primitive 71st root of unity maps the possible X one to one onto the field of 2³⁵ elements, where the equation is quadratic. It has two solutions or none when T is not 0 there, and one solution when T is 0, which happens only for c = d. So the number of solutions is twice the number of solvable systems, less the number of kept pairs with b_j = −a_j at every j other than 0.

## Unit records

logs.tar.gz holds the 157 logs with the plan, the settings, and the driver's summary. The home directory is written $HOME in them and the host name bos-game, and nothing else is changed. units.json holds the counters. `wil71_checks.py logs` (unit-check.txt) requires that the logs, markers, and rows files are those of the plan, that every line of every log has the expected form, that both known-answer checks and the level test passed, that the counters agree within each log and with the summary, that no unit reports a quadruple or a skipped system, that the units of a group list the same rows a and those of a range the same rows b, and that the files were written when their unit ended. It found no problem.

The wall times of the units add up to 1,723,737 s. The threads used 3,577 hours of CPU time, about 805,000 s on each of the 16. The rest is mostly time in which other programs used the host, among it about three days in which unit g0-a0.1-b4.5-s7.8 was stopped. The host restarted on 2026-12-15. The units up to g3-a0.1-b3.6-s4.7 had ended by 2026-12-13, and the driver ran the other 16 from 2026-12-23.

## Recount of the work

`wil_recount cover` goes through every code of every group and keeps the rows whose power spectrum is at most 284 at every frequency and, for a, that are the least of their images. For every unit it then counts the comparisons of a row a with a set of rows b that share the 17 leading bits of their codes. Over the units of one range of b, these run through every row a and every such set. `wil_recount complement` counts the kept pairs with b_j = −a_j. The rows a, the rows b of every range, the comparisons, and the number of solutions equal the engine's counters in all 157 units (recount.txt, account.txt). The number of solutions is twice the number of solvable systems in every unit but g0-a0.1-b4.5-s7.8, where it is 3 less, and the 3 kept pairs with b_j = −a_j lie in that unit.

Rounding cannot reject an admissible row: the engine allows 10⁻⁶ above the bound, and the least excess over 284 of a rejected row is 3.9 × 10⁻⁶. The filter on pairs is not safe in this way. The engine rounds the spectra to single precision before it takes the levels, so it can drop a pair that meets the bound when the two sides round across one level boundary. `wil_recount cover` solves every pair that this can affect. There are 10,241,535 cases of a pair and a frequency with both sides next to one boundary (within 10⁻⁴ for b and 5 × 10⁻⁵ for a). In 55,099 of them the pair meets the bound at every frequency, and in 190 of those the engine drops it. None of these pairs gives a quadruple.

| Group | Absolute row sums of a and b | Rows a | Rows b | Pairs kept and solved | Ratio to the estimate |
| --- | --- | --- | --- | --- | --- |
| 0 | 11, 9 | 8,891,720 | 291,517,996 | 14,131,372,113,905 | 1.002 |
| 1 | 13, 9 | 6,856,945 | 291,517,996 | 11,879,205,521,959 | 0.999 |
| 2 | 15, 5 | 7,492,414 | 332,297,000 | 14,827,060,010,361 | 0.998 |
| 3 | 15, 7 | 7,492,414 | 345,652,755 | 16,089,415,254,493 | 1.000 |

The estimate comes from 100,000 rows of each kind drawn by `wil_recount estimate`, with a relative standard error of 0.003 (pair-estimate.txt). The plan of the run estimated the pairs from 2,000 rows of each kind, where that error is 0.022, and was off by 2 to 4 percent. The systems are solvable for half of the pairs in every group, within 1.5 standard deviations.

## Sub-units and planted solutions

`wil71_checks.py draw` drew two sub-units in every group (draw.txt), each one of 16 parts of the rows a, one of 60 ranges of the codes of b, and one of 512 ranges of the leading bits. `wil_recount unit` counted the rows, the comparisons, the kept pairs, the solvable systems, the solutions, the solutions with admissible row sums, and the quadruples in each. The binary of the run gives the same numbers in all eight. Five of them hold 1,087,502,328 kept pairs, and the other three have nothing to compare (sub-units.txt, sub-units.tar.gz).

`wil71_checks.py plant-engine` writes a copy of hkt_census.c in which chosen rows a, after every test on a alone, are given the autocorrelations that make a chosen triple (b, c, d) complete them. All later steps are unchanged. In every sub-unit 50 rows a were chosen, each with a row b that the level test keeps and with c and d drawn at random with admissible row sums and a pattern in the range. The copy wrote exactly the 50 planted quadruples in each of the eight sub-units.

## Known quadruples

The board holds one quadruple of four symmetric rows at each of the orders 69, 75, and 79. `wil71_checks.py locate` names the unit in which the engine must meet it for a given split. The binary of the run found each of them in that unit, among 26,499,334,554 kept pairs at 69, 830,972,234 at 75, and 186,531,862 at 79 (known/).

## Smaller orders

The binary of the run, with the same driver and 24 units per group, ran the whole censuses at 25, 35, 39, 41, 43, 45, 47, 49, 51, 53, 55, 57, and 59 (small-orders/). `wil71_checks.py classes` compares sets of classes under equiv-v1, not counts. They equal those of the board's censuses, which are empty at 35, 47, 53, and 59. `wil_recount census` gives the board's classes at every odd order from 25 to 45.

## Second host

`wil71_checks.py draw` also drew one unit in every group among those with 10⁹ to 1.2 × 10¹¹ pairs. They ran again on the host archdesktop with a binary built there (GCC 16.2.1, three threads), and so did g3-a0.1-b4.6-s3.7, a unit from after the restart of bos-game. In groups 0 and 2 the range of b was cut in two to save memory. The rows, the pairs kept by the coarse and the full level test, the solvable systems, the solutions, and the solutions with admissible row sums equal those of the run in all five units, summed over the two halves where the range was cut (rerun/). The five units hold 234,058,533,607 pairs, 0.4 percent of the total.

## What was not recounted

Which pairs a unit keeps and what their systems give was recounted only in the sub-units and in the units that ran twice. For the other units the result rests on one run of one engine.
