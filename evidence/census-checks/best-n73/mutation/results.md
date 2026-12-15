| mutant | target | intent | SC | SO | PL | CV | same as ref | notes |
|---|---|---|---|---|---|---|---|---|
| M00_reference | - | unmutated engine | . | . | . | . | - |  |
| r1_d0_plus_only | R1 | admissible row sums: only d_0 = +1 is tried (d_0 = -1 dropped) | . | x | . | . | False |  |
| r1_negative_sum | R1 | D normalised to row sum -sqrt(4n-3) instead of +sqrt(4n-3) | . | . | . | . | False |  |
| r2_drop_last_multiplier | R2 | multiplier t = H left out of the orbit-minimum test (loosens R2) | . | . | . | x | False |  | CV: d_kept 11278303 != 11178678, d_sig 1412857 != 1400391 |
| r2_strict_le | R2 | orbit minimum test r <= c: D fixed by a multiplier is dropped | . | x | . | x | False |  | CV: d_kept 11178003 != 11178678 |
| r2_orbit_max | R2 | orbit maximum kept instead of orbit minimum | . | . | . | . | False |  |
| r2_wrong_fold | R2 | multiplier table folds m = H wrongly (m >= H) | x | x | x | x | False | e_def n=13: multiplier table disagrees with the row form; e_def n=21: multiplier table disagrees with the row form; e_def n=31: multiplier table disagrees with  | CV: rc=1 |
| r2_drop_orbit_member | R2 | D orbit minima whose code has bits 1 and 2 set are dropped | . | x | . | x | False |  | CV: d_kept 8995740 != 11178678, d_sig 1127905 != 1400391 |
| r3_dceil_tight | R3 | D spectrum ceiling 4n-3 -> 4n-3.5 | . | . | . | x | False |  | CV: d_ceil 397220598 != 402420258, d_kept 11034241 != 11178678, d_sig 1382236 != 1400391 |
| r3_dceil_neg_relax | R3 | D spectrum ceiling relaxation +1e-6 -> -1e-6 | . | . | . | . | True |  |
| r3_aceil_tight | R3 | A spectrum ceiling 4n-2 -> 4n-2.5 (table build) | . | . | x | x | False |  | CV: piece_rows 3651749 != 3707776 |
| r3_aceil_neg_relax | R3 | A spectrum ceiling relaxation +1e-6 -> -1e-6 (table build) | . | . | . | . | True |  |
| r3_paircap_neg_relax | R3 | pair cap 4n-2-PSD_D relaxation +1e-6 -> -1e-6 (index and fine test) | . | . | . | . | False |  |
| r3_paircap_tight | R3 | pair cap 4n-2-PSD_D -> 4n-2.5-PSD_D (index and fine test) | . | . | x | . | False |  |
| r3_fine_level_off1 | R3 | fine-test cap level one too low (level(cap) - 1) | . | . | x | . | False |  |
| r3_index_level_off1 | R3 | index bitmap read one level too low (rows at level(cap) excluded) | . | . | x | . | False |  |
| r3_cap_return | R3 | D row skipped when some cap < 1.5 instead of < 1 | . | . | . | . | False |  |
| r4_half | R4 | R4 threshold (4n - PSD_D(k*))/2 instead of /3 (fine test and index) | . | x | . | . | False |  |
| r4_kstar_max | R4 | k* = frequency of the largest PSD_D instead of the least | . | . | . | . | False |  |
| r4_index_neg_off1 | R4 | R4 index excludes rows at the threshold level too (l instead of l-1) | . | x | . | . | False |  |
| r5_low_byte_reversed | R5 | block build tests the PSD of code 2i+1 (low bit set) but stores 2i | . | x | . | x | False |  | CV: piece_rows 3703024 != 3707776 |
| r5_last_block | R5 | block loop stops one block early (last 128 half-codes of a piece dropped) | . | x | . | x | False |  | CV: piece_rows 3707773 != 3707776 |
| r6_drop_const | R6 | signature test without the sig_of(all-ones) term | . | x | . | x | False |  | CV: d_sig 1394546 != 1400391 |
| r6_one_fewer_condition | R6 | signature uses one parity condition fewer (loosens R6) | . | . | . | . | True |  |
| r7_t1_one | R7 | patterns with t_1 = 1 solved instead of t_1 = 0 (completion choice flipped) | . | x | x | . | False |  |
| r8_plain_flip | R8 | plain solve (t = 0) keeps y_1 = 1 instead of y_1 = 0 | . | . | x | . | False |  |
| r9_plain_le | R9 | plain solve (t = 0) R9 test c <= v: drops every B = C solution | . | x | x | . | False |  |
| r9_mu_off1 | R9 | highest set bit of t off by one (mu - 1) in the reduced solve | x | x | x | x | False | e_def n=21: reduced solve: a solution is not the R8/R9 representative; e_def n=31: reduced solve: a solution is not the R8/R9 representative; e_def n=43: reduce | CV: rc=1 |
| r9_mu_slot_dropped | R9 | slot mu-1 not overwritten with code bit H-1 in batch_fill | x | x | x | x | False | e_def n=13: reduced solve disagrees on the nullity; e_def n=21: reduced solve disagrees on the nullity; e_def n=31: reduced solve returned a non-solution; e_def | CV: rc=1 |
| s1_rhs_const_flip | stage 1 | stage-1 right side of D without the constant 1 (tD = tmap(ud0) instead of tmap(not ud0)) | . | x | . | x | False | unit73: a pattern is outside the class of its consistency table | CV: rc=1 |
| s1_rhs_const_flip_cls | stage 1 | constant flipped in both the D pattern and the D class label | . | x | . | . | False |  |
| s2_col_drop_row | stage 2 | stage-2 columns lose the last row (lag H) | x | x | x | x | False | e_def n=13: stage-2 column build disagrees with the row build; e_def n=21: stage-2 column build disagrees with the row build; e_def n=31: stage-2 column build d | CV: rc=1 |
| s2_both_drop_row | stage 2 | stage-2 columns and the reference rows both lose lag H | x | x | x | x | False | e_def n=13: stage-2 identity fails; e_def n=21: stage-2 identity fails; e_def n=31: stage-2 identity fails; e_def n=43: stage-2 identity fails; e_def n=7: stage | CV: rc=1 |
| s2_one_entry | stage 2 | one entry of M2 flipped (EA_ at u = 2, k = 3) | x | x | x | x | False | e_def n=13: stage-2 column build disagrees with the row build; e_def n=21: stage-2 column build disagrees with the row build; e_def n=31: stage-2 column build d | CV: rc=1 |
| s2_G_bit | stage 2 | right side G(t) of the D completions off by one bit (gD[e] ^ 1) | . | x | . | . | False |  |
| cc_gray_index | C6 | table entry of kernel member m used instead of its Gray image mg | . | . | x | . | False |  |
| cc_one_word | C6 | only the first stored word is tested (loosens the table) | . | . | . | . | False |  |
| cc_wrong_word | C6 | second stored word perturbed (not a left null vector) | . | x | x | x | False | e_def n=21: consistency table spot check failed; e_def n=31: consistency table spot check failed; e_def n=43: consistency table spot check failed; e_wide n=21:  | CV: rc=1 |
| cls_key_off1 | C6 class | D row scans the A range of class key ^ 1 | . | x | x | . | False | plant class 0: a pattern is outside the class of its consistency table |
| cls_both_shift | C6 class | A label and D label both xored with 1 (pair class unchanged) | . | . | x | . | True | plant class 0: a pattern is outside the class of its consistency table |
| range_last_row | C6 class | last A row of every class range is not scanned (hi - 1) | . | x | x | . | False |  |
| piece_gap | pieces | piece upper bound one half-code short (gap between pieces) | . | x | . | . | False |  |
| cap_silent | cap | nullity cap drops systems without counting them (cap 20) | . | . | . | . | True |  |
| cap_silent_low | cap | nullity cap 3, dropped without counting | . | . | x | . | False |  |
| paf_skip_lagH | C4 exact | exact PAF check skips lag H | . | . | . | . | True |  |
| lagok_skip_lagH | C4 shortcut | code-level lag test skips lag H | . | . | . | . | True |  |
| lagf_wrong_lag5 | C4 shortcut | lagf off by 2 at lag 5 | x | x | x | x | False | e_def n=13: code-level lag formula disagrees with the PAF; e_def n=21: code-level lag formula disagrees with the PAF; e_def n=31: code-level lag formula disagre | CV: rc=1 |
| tgt12_lag2 | C4 shortcut | packed lag-1/lag-2 target off by one at lag 2 | . | x | x | . | False |  |
| dis12_mask | C4 shortcut | dis12 lag-2 mask MASKH >> 1 instead of >> 2 | x | x | x | x | False | e_def n=13: lag-2 shortcut disagrees with the PAF; e_def n=21: lag-2 shortcut disagrees with the PAF; e_def n=31: lag-2 shortcut disagrees with the PAF; e_def n | CV: rc=1 |
