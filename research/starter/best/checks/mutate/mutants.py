"""Mutants of best_hkt2.c for the mutation test of the order-73 census checks.

Each mutant is a list of exact (old, new) replacements on best_hkt2.c; every
old string must occur exactly once in the file at the time it is applied,
except that an old string prefixed "ALL:" replaces every occurrence (at least one).
"""

from __future__ import annotations

from typing import NamedTuple


class Mutant(NamedTuple):
    mid: str
    target: str
    intent: str
    edits: list[tuple[str, str]]


MUTANTS: list[Mutant] = [
    # ---------------------------------------------------------------- R1
    Mutant(
        "r1_d0_plus_only",
        "R1",
        "admissible row sums: only d_0 = +1 is tried (d_0 = -1 dropped)",
        [("for (int d0 = 1; d0 >= -1; d0 -= 2) {\n        int num = 2 * H + d0 - root;",
          "for (int d0 = 1; d0 >= 1; d0 -= 2) {\n        int num = 2 * H + d0 - root;")],
    ),
    Mutant(
        "r1_negative_sum",
        "R1",
        "D normalised to row sum -sqrt(4n-3) instead of +sqrt(4n-3)",
        [("int num = 2 * H + d0 - root;", "int num = 2 * H + d0 + root;")],
    ),
    # ---------------------------------------------------------------- R2
    Mutant(
        "r2_drop_last_multiplier",
        "R2",
        "multiplier t = H left out of the orbit-minimum test (loosens R2)",
        [("    for (int t = 2; t <= H; t++) if (gcd_int(t, N) == 1) cnt++;",
          "    for (int t = 2; t <= H - 1; t++) if (gcd_int(t, N) == 1) cnt++;"),
         ("    for (int t = 2; t <= H; t++) {\n        if (gcd_int(t, N) != 1) continue;\n        cw dest",
          "    for (int t = 2; t <= H - 1; t++) {\n        if (gcd_int(t, N) != 1) continue;\n        cw dest")],
    ),
    Mutant(
        "r2_strict_le",
        "R2",
        "orbit minimum test r <= c: D fixed by a multiplier is dropped",
        [("        if (r < c) return 0;", "        if (r <= c) return 0;")],
    ),
    Mutant(
        "r2_orbit_max",
        "R2",
        "orbit maximum kept instead of orbit minimum",
        [("        if (r < c) return 0;", "        if (r > c) return 0;")],
    ),
    Mutant(
        "r2_wrong_fold",
        "R2",
        "multiplier table folds m = H wrongly (m >= H)",
        [("int m = (int)(((long long)t * j) % N); if (m > H) m = N - m;",
          "int m = (int)(((long long)t * j) % N); if (m >= H) m = N - m; if (m < 1) m = 1;")],
    ),
    Mutant(
        "r2_drop_orbit_member",
        "R2",
        "D orbit minima whose code has bits 1 and 2 set are dropped",
        [("if (!nodec && !d_canonical((cw)c)) continue;",
          "if (!nodec && (!d_canonical((cw)c) || (c & 3) == 3)) continue;")],
    ),
    # ---------------------------------------------------------------- R3
    Mutant(
        "r3_dceil_tight",
        "R3",
        "D spectrum ceiling 4n-3 -> 4n-3.5",
        [("const double ceil_d = 4.0 * N - 3.0 + 1e-6;", "const double ceil_d = 4.0 * N - 3.5;")],
    ),
    Mutant(
        "r3_dceil_neg_relax",
        "R3",
        "D spectrum ceiling relaxation +1e-6 -> -1e-6",
        [("const double ceil_d = 4.0 * N - 3.0 + 1e-6;", "const double ceil_d = 4.0 * N - 3.0 - 1e-6;")],
    ),
    Mutant(
        "r3_aceil_tight",
        "R3",
        "A spectrum ceiling 4n-2 -> 4n-2.5 (table build)",
        [("const double ceil_a = 4.0 * N - 2.0 + 1e-6;", "const double ceil_a = 4.0 * N - 2.5;")],
    ),
    Mutant(
        "r3_aceil_neg_relax",
        "R3",
        "A spectrum ceiling relaxation +1e-6 -> -1e-6 (table build)",
        [("const double ceil_a = 4.0 * N - 2.0 + 1e-6;", "const double ceil_a = 4.0 * N - 2.0 - 1e-6;")],
    ),
    Mutant(
        "r3_paircap_neg_relax",
        "R3",
        "pair cap 4n-2-PSD_D relaxation +1e-6 -> -1e-6 (index and fine test)",
        [("capL[k] = (uint8_t)lev_of(4.0 * N - 2.0 - psd[k] + 1e-6, FLEV);",
          "capL[k] = (uint8_t)lev_of(4.0 * N - 2.0 - psd[k] - 1e-6, FLEV);"),
         ("double cap = 4.0 * N - 2.0 - psd[k] + 1e-6;", "double cap = 4.0 * N - 2.0 - psd[k] - 1e-6;")],
    ),
    Mutant(
        "r3_paircap_tight",
        "R3",
        "pair cap 4n-2-PSD_D -> 4n-2.5-PSD_D (index and fine test)",
        [("capL[k] = (uint8_t)lev_of(4.0 * N - 2.0 - psd[k] + 1e-6, FLEV);",
          "capL[k] = (uint8_t)lev_of(4.0 * N - 2.5 - psd[k], FLEV);"),
         ("double cap = 4.0 * N - 2.0 - psd[k] + 1e-6;", "double cap = 4.0 * N - 2.5 - psd[k];")],
    ),
    Mutant(
        "r3_fine_level_off1",
        "R3",
        "fine-test cap level one too low (level(cap) - 1)",
        [("capL[k] = (uint8_t)lev_of(4.0 * N - 2.0 - psd[k] + 1e-6, FLEV);",
          "capL[k] = (uint8_t)(lev_of(4.0 * N - 2.0 - psd[k] + 1e-6, FLEV) - 1);")],
    ),
    Mutant(
        "r3_index_level_off1",
        "R3",
        "index bitmap read one level too low (rows at level(cap) excluded)",
        [("const uint64_t *b = T->bmp + ((size_t)k * nlev + l) * cwd;",
          "const uint64_t *b = T->bmp + ((size_t)k * nlev + (l > 0 ? l - 1 : 0)) * cwd;")],
    ),
    Mutant(
        "r3_cap_return",
        "R3",
        "D row skipped when some cap < 1.5 instead of < 1",
        [("if (cap < 1.0) return;", "if (cap < 1.5) return;")],
    ),
    # ---------------------------------------------------------------- R4
    Mutant(
        "r4_half",
        "R4",
        "R4 threshold (4n - PSD_D(k*))/2 instead of /3 (fine test and index)",
        [("if (!NOMAX_) thrL = lev_of((4.0 * N - psd[kstar]) / 3.0 - 1e-6, FLEV);",
          "if (!NOMAX_) thrL = lev_of((4.0 * N - psd[kstar]) / 2.0 - 1e-6, FLEV);"),
         ("int l = lev_of((4.0 * N - psd[kstar]) / 3.0 - 1e-6, nlev);",
          "int l = lev_of((4.0 * N - psd[kstar]) / 2.0 - 1e-6, nlev);")],
    ),
    Mutant(
        "r4_kstar_max",
        "R4",
        "k* = frequency of the largest PSD_D instead of the least",
        [("for (int k = 1; k < H; k++) if (psd[k] < psd[kstar]) kstar = k;",
          "for (int k = 1; k < H; k++) if (psd[k] > psd[kstar]) kstar = k;")],
    ),
    Mutant(
        "r4_index_neg_off1",
        "R4",
        "R4 index excludes rows at the threshold level too (l instead of l-1)",
        [("if (l > 0) bneg = T->bmp + ((size_t)kstar * nlev + (l - 1)) * cwd;",
          "if (l > 0) bneg = T->bmp + ((size_t)kstar * nlev + l) * cwd;")],
    ),
    # ---------------------------------------------------------------- R5
    Mutant(
        "r5_low_byte_reversed",
        "R5",
        "block build tests the PSD of code 2i+1 (low bit set) but stores 2i",
        [("const double *t = SINB_ + (size_t)((i & 127) << 1) * h;",
          "const double *t = SINB_ + (size_t)(((i & 127) << 1) | 1) * h;")],
    ),
    Mutant(
        "r5_last_block",
        "R5",
        "block loop stops one block early (last 128 half-codes of a piece dropped)",
        [("for (long long blk = lo >> 7; blk <= (hi - 1) >> 7; blk++) {",
          "for (long long blk = lo >> 7; blk < (hi - 1) >> 7; blk++) {")],
    ),
    # ---------------------------------------------------------------- R6
    Mutant(
        "r6_drop_const",
        "R6",
        "signature test without the sig_of(all-ones) term",
        [("if ((sig_of(ud0) ^ sig_of(MASKH)) != ASIG_) continue;", "if (sig_of(ud0) != ASIG_) continue;")],
    ),
    Mutant(
        "r6_one_fewer_condition",
        "R6",
        "signature uses one parity condition fewer (loosens R6)",
        [("for (int c = 0; c < NNULL_; c++) s |= parc(LN_[c] & u0) << c;",
          "for (int c = 0; c < NNULL_ - 1; c++) s |= parc(LN_[c] & u0) << c;")],
    ),
    # ---------------------------------------------------------------- R7
    Mutant(
        "r7_t1_one",
        "R7",
        "patterns with t_1 = 1 solved instead of t_1 = 0 (completion choice flipped)",
        [("const int same = (int)(tD & 1) == e;", "const int same = (int)(tD & 1) != e;"),
         ("cw de = ((int)(r->tD & 1) == e) ? r->tD : (r->tD ^ NBSTAR_);",
          "cw de = ((int)(r->tD & 1) != e) ? r->tD : (r->tD ^ NBSTAR_);")],
    ),
    # ---------------------------------------------------------------- R8, R9
    Mutant(
        "r8_plain_flip",
        "R8",
        "plain solve (t = 0) keeps y_1 = 1 instead of y_1 = 0",
        [("if (v & 1) continue;                       /* R8 */", "if (!(v & 1)) continue;                    /* R8 */")],
    ),
    Mutant(
        "r9_plain_le",
        "R9",
        "plain solve (t = 0) R9 test c <= v: drops every B = C solution",
        [("if (c < v) continue;                       /* R9 */", "if (c <= v) continue;                      /* R9 */")],
    ),
    Mutant(
        "r9_mu_off1",
        "R9",
        "highest set bit of t off by one (mu - 1) in the reduced solve",
        [("static inline int msb_of(cw t) { return CWB - 1 -", "static inline int msb_of(cw t) { return CWB - 2 -")],
    ),
    Mutant(
        "r9_mu_slot_dropped",
        "R9",
        "slot mu-1 not overwritten with code bit H-1 in batch_fill",
        [("    if (mu < H - 1) B->col[mu - 1].w[l] = lc[H - 1] ^ ck[H - 1];\n", "")],
    ),
    # ---------------------------------------------------------------- stage 1
    Mutant(
        "s1_rhs_const_flip",
        "stage 1",
        "stage-1 right side of D without the constant 1 (tD = tmap(ud0) instead of tmap(not ud0))",
        [("r->tD = tmap((cw)(~ud0 & MASKH));", "r->tD = tmap((cw)(ud0 & MASKH));")],
    ),
    Mutant(
        "s1_rhs_const_flip_cls",
        "stage 1",
        "constant flipped in both the D pattern and the D class label",
        [("r->tD = tmap((cw)(~ud0 & MASKH));", "r->tD = tmap((cw)(ud0 & MASKH));"),
         ("r->cls = cls_r((cw)(~ud0 & MASKH));", "r->cls = cls_r((cw)(ud0 & MASKH));")],
    ),
    # ---------------------------------------------------------------- stage 2
    Mutant(
        "s2_col_drop_row",
        "stage 2",
        "stage-2 columns lose the last row (lag H)",
        [("col[u - 1] = (cw)(X >> 1) & MASKH;", "col[u - 1] = (cw)(X >> 1) & (MASKH >> 1);")],
    ),
    Mutant(
        "s2_both_drop_row",
        "stage 2",
        "stage-2 columns and the reference rows both lose lag H",
        [("col[u - 1] = (cw)(X >> 1) & MASKH;", "col[u - 1] = (cw)(X >> 1) & (MASKH >> 1);"),
         ("row[k - 1] = (cw)((F ^ rotl(F, k)) >> 1) & MASKH;",
          "row[k - 1] = (cw)((F ^ rotl(F, k)) >> 1) & (k == H ? 0 : MASKH);")],
    ),
    Mutant(
        "s2_one_entry",
        "stage 2",
        "one entry of M2 flipped (EA_ at u = 2, k = 3)",
        [("if ((E_[k] >> u) & 1) a |= (uw)1 << k;", "if ((E_[k] >> u) & 1) a |= (uw)1 << k;\n            if (u == 2 && k == 3) a ^= (uw)1 << k;")],
    ),
    Mutant(
        "s2_G_bit",
        "stage 2",
        "right side G(t) of the D completions off by one bit (gD[e] ^ 1)",
        [("r->gD[e] = s2_G(symh_word(de)) ^ G0_ ^ ud1;", "r->gD[e] = s2_G(symh_word(de)) ^ G0_ ^ ud1 ^ 1;")],
    ),
    # ---------------------------------------------------------------- C6 consistency table
    Mutant(
        "cc_gray_index",
        "C6",
        "table entry of kernel member m used instead of its Gray image mg",
        [("const cw *e2 = CC_ + (size_t)(ibuf[s & (RING - 1)] ^ CCKM_[mg]) * CCK_;",
          "const cw *e2 = CC_ + (size_t)(ibuf[s & (RING - 1)] ^ CCKM_[m]) * CCK_;")],
    ),
    Mutant(
        "cc_one_word",
        "C6",
        "only the first stored word is tested (loosens the table)",
        [("for (int i = 0; i < CCK_; i++) bad |= parc(e2[i] & bb);", "for (int i = 0; i < 1; i++) bad |= parc(e2[i] & bb);")],
    ),
    Mutant(
        "cc_wrong_word",
        "C6",
        "second stored word perturbed (not a left null vector)",
        [("for (int i = 0; i < CCK_; i++) e[i] = (i < c) ? nv[i] : 0;",
          "for (int i = 0; i < CCK_; i++) e[i] = (i < c) ? (nv[i] ^ (i == 1 ? (cw)2 : 0)) : 0;")],
    ),
    # ---------------------------------------------------------------- class and piece partition
    Mutant(
        "cls_key_off1",
        "C6 class",
        "D row scans the A range of class key ^ 1",
        [("const int key = beta ^ dr->cls;", "const int key = beta ^ dr->cls ^ 1;")],
    ),
    Mutant(
        "cls_both_shift",
        "C6 class",
        "A label and D label both xored with 1 (pair class unchanged)",
        [("ALL:cvec_push(&vec[th], y, cls_r(gf2_mul(M1ROW_, y) ^ U0C_));",
          "cvec_push(&vec[th], y, cls_r(gf2_mul(M1ROW_, y) ^ U0C_) ^ (QB_ ? 1 : 0));"),
         ("r->cls = cls_r((cw)(~ud0 & MASKH));", "r->cls = cls_r((cw)(~ud0 & MASKH)) ^ (QB_ ? 1 : 0);")],
    ),
    Mutant(
        "range_last_row",
        "C6 class",
        "last A row of every class range is not scanned (hi - 1)",
        [("long long lo = T->sigstart[key], hi = T->sigstart[key + 1];",
          "long long lo = T->sigstart[key], hi = T->sigstart[key + 1] - 1;")],
    ),
    Mutant(
        "piece_gap",
        "pieces",
        "piece upper bound one half-code short (gap between pieces)",
        [("atable_build(&T, nhalf * pc / pieces, nhalf * (pc + 1) / pieces, alist, probeA, mem_mb);",
          "atable_build(&T, nhalf * pc / pieces, nhalf * (pc + 1) / pieces - 1, alist, probeA, mem_mb);")],
    ),
    # ---------------------------------------------------------------- nullity cap
    Mutant(
        "cap_silent",
        "cap",
        "nullity cap drops systems without counting them (cap 20)",
        [("if (nf + 2 > MAXFREE) { st->capped++; continue; }", "if (nf + 2 > MAXFREE) { continue; }"),
         ("if (nf > MAXFREE) { st->capped++; return; }", "if (nf > MAXFREE) { return; }")],
    ),
    Mutant(
        "cap_silent_low",
        "cap",
        "nullity cap 3, dropped without counting",
        [("#define MAXFREE 20", "#define MAXFREE 3"),
         ("if (nf + 2 > MAXFREE) { st->capped++; continue; }", "if (nf + 2 > MAXFREE) { continue; }"),
         ("if (nf > MAXFREE) { st->capped++; return; }", "if (nf > MAXFREE) { return; }")],
    ),
    # ---------------------------------------------------------------- exact checks and shortcuts
    Mutant(
        "paf_skip_lagH",
        "C4 exact",
        "exact PAF check skips lag H",
        [("    for (int k = 1; k <= H; k++)\n        if (popu(wb ^ rotr(wb, k))",
          "    for (int k = 1; k < H; k++)\n        if (popu(wb ^ rotr(wb, k))")],
    ),
    Mutant(
        "lagok_skip_lagH",
        "C4 shortcut",
        "code-level lag test skips lag H",
        [("    for (int k = 1; k <= H; k++)\n        if (lagf(a, za, k)", "    for (int k = 1; k < H; k++)\n        if (lagf(a, za, k)")],
    ),
    Mutant(
        "lagf_wrong_lag5",
        "C4 shortcut",
        "lagf off by 2 at lag 5",
        [("    return 2 * popc((y ^ (y >> k)) & ((one << (H - k)) - 1))",
          "    return (k == 5 ? 2 : 0) + 2 * popc((y ^ (y >> k)) & ((one << (H - k)) - 1))")],
    ),
    Mutant(
        "tgt12_lag2",
        "C4 shortcut",
        "packed lag-1/lag-2 target off by one at lag 2",
        [("const int tgt12 = (N - 3 - uD[1]) + 256 * (N - 6 - uD[2]);",
          "const int tgt12 = (N - 3 - uD[1]) + 256 * (N - 5 - uD[2]);")],
    ),
    Mutant(
        "dis12_mask",
        "C4 shortcut",
        "dis12 lag-2 mask MASKH >> 1 instead of >> 2",
        [("256 * (popc((y ^ (y >> 2)) & (MASKH >> 2))", "256 * (popc((y ^ (y >> 2)) & (MASKH >> 1))")],
    ),
]
