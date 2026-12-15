# Mutation test of the best_hkt2.c census checks

Each of 48 mutants changes one step of research/starter/best/best_hkt2.c (engine best-census-hkt-v2): a reduction R1 to R9, the stage-1 or stage-2 build, the consistency table (C6), the class and piece split, the nullity cap, or the final integer test (C4). The harness is research/starter/best/checks/mutate/: `mutants.py` lists the edits and the intent of each, `run.py prepare`, `run.py run` and `run.py report` build and test them, and `piece_cover.c` counts the A rows of one piece by class label from the definitions of best_cover.c.

Every mutant was run, one job at a time on four threads, against four checks:

- SC: the startup self-checks of the engine abort.
- SO: the default and `-DWIDE` builds at n = 3, 7, 13, 21, 31 and 43 must exit 0, cap no system, write only valid quadruples and give 1, 2, 2, 7, 2 and 5 classes under equiv-v1.
- PL: best_plant.c built against the mutant must recover 40 planted solutions in each of classes 0, 85 and 511 at n = 73.
- CV: one unit at n = 73 (`BEST_QB=9 BEST_CLASS=85 BEST_PIECES=542 BEST_PIECE=271`, D list enumerated by the mutant) must reproduce the D counts of evidence/census-units/best-n73/coverage.txt and the piece's A rows counted by piece_cover (3,707,776), must not pass more pairs than the unit's predicted covered pairs, and must cap no system.

`results.md` is the table `run.py report` prints ("x" marks the checks that caught a mutant), `results/<id>.json` the raw outcome of each mutant, `diffs/<id>.diff` its change to best_hkt2.c. `M00_reference` is the unmutated engine.

36 mutants are caught. Of the other 12:

- Nine cannot change the result at n = 73. r1_negative_sum, r2_orbit_max and r4_kstar_max pick other representatives of the same classes. r3_dceil_neg_relax and r3_aceil_neg_relax move a ceiling by 2e-6 across a window that coverage.txt shows holds no admissible row (no D row lies within 1e-6 of 289, and the 36 A rows within 1e-6 of 290 are all about 9.4e-7 above it). r6_one_fewer_condition and cc_one_word loosen a filter; the dropped parity condition is implied by the others, because the sum over k = 1..H of the stage-1 right side 1 + uA(k) + uD(k) equals H(H + 1), an even number, for every skew A and every symmetric D of row sum ±sqrt(4n - 3). lagok_skip_lagH and paf_skip_lagH weaken the final test, so they could only admit false solutions.
- cap_silent drops the systems over the nullity cap without counting them. It changes nothing at the orders tested, but it shows that the engine's count of capped systems is not checked by anything else.
- r3_paircap_neg_relax (tightens the pair cap 4n - 2 - PSD_D by 2e-6, losing 15 of the unit's 34.4 million pairs) and r3_cap_return (skips a D row when a pair cap is below 1.5, losing 1.72 million index pairs) remove pairs that should pass the pairwise spectral test. Neither is caught, and neither changes the output at n = 57.
