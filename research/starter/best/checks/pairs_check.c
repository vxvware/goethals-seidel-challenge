/* pairs_check.c -- independent recheck of the (A, D) pairs that one unit of a
 * best_hkt2 census passes to its stage-1/stage-2 solve.
 *
 *   build: gcc -O2 -march=native -fopenmp pairs_check.c -lm -o pairs_check
 *   run:   ./pairs_check <prefix> <dlist.bin> <threads>
 *
 * Inputs are the D list file of the census (BEST_DFILE) and the dump of one
 * unit written by best_hkt2_dump (prefix.meta, prefix.pairs: one uint64
 * (d << shift) | (a/2 - lo) per pair, shift and lo from the meta file).  From the meta
 * file it takes n, the unit (class b, piece i of p) and the q class forms
 * rho_i, which define the class labels of the census; it checks that each
 * rho_i vanishes on the kernel of M1 and uses nothing else of the engine.
 *
 * Everything else is computed here from the definitions of the paper
 * (best_matrix_73.tex): rows from their codes, PSD from the DFT, u_x(k) from
 * the number of sign changes of x at lag k (Lemma fourn), M1 with ones at
 * mu(k) and mu(k/2), r = 1 + u_a + u_d (equation stage1), the stage-1
 * solvability conditions (left kernel of M1), and the class of a pair as
 * (rho_i . t) for a solution t of M1 t = r.  A pair (a, d) belongs to the
 * unit iff a = 2h with h in [nhalf i/p, nhalf (i+1)/p), d is in the D list,
 * the system M1 t = r(a, d) is solvable and its class is b.  It passes the
 * exact test iff, in double precision,
 *     psd_a(k) <= 4n - 2 - psd_d(k) + 1e-6          for k = 1..m, and
 *     psd_a(k*) >= (4n - psd_d(k*))/3 - 1e-6,
 * k* the least k at which psd_d is smallest (F1 and N3 of the paper).
 *
 * Output: the number of exact-passing pairs of the unit, how many of them are
 * missing from the engine's dump (must be 0), the engine's extra pairs (and
 * whether each still lies in the unit), the smallest margin to the bounds
 * among the exact-passing pairs, and D rows whose minimum of psd_d is attained
 * at two frequencies within 1e-9 (where k* is decided by rounding).
 *
 * Nothing here is taken from best_hkt2.c: no code, no tables.
 */
#define _GNU_SOURCE
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef unsigned __int128 u128;
static int n, m;                     /* m = (n-1)/2 */
static double SN[128][128], CS[128][128];   /* sin, cos of 2 pi (j k mod n) / n */

static void fail(const char *s) { fprintf(stderr, "pairs_check: %s\n", s); exit(2); }

/* the n entries of a row as a bit word, bit j set iff x_j = -1 */
static u128 skew_row(uint64_t code) {
    u128 w = 0;
    for (int j = 1; j <= m; j++)
        if ((code >> (j - 1)) & 1) w |= (u128)1 << j;           /* x_j = -1 */
        else w |= (u128)1 << (n - j);                           /* x_{-j} = -x_j = -1 */
    return w;
}
static u128 sym_row(uint64_t code) {
    u128 w = code & 1;
    for (int j = 1; j <= m; j++)
        if ((code >> j) & 1) w |= ((u128)1 << j) | ((u128)1 << (n - j));
    return w;
}
static inline int xval(u128 w, int j) { return ((w >> j) & 1) ? -1 : 1; }
static inline int pop128(u128 x) { return __builtin_popcountll((uint64_t)x) + __builtin_popcountll((uint64_t)(x >> 64)); }
/* u_x(k) mod 2 for k = 1..m, bit k-1: u = e/2, e = #{j : x_j != x_{j+k}} */
static uint64_t upar(u128 w) {
    uint64_t r = 0;
    const u128 full = (n == 128) ? ~(u128)0 : (((u128)1 << n) - 1);
    for (int k = 1; k <= m; k++) {
        u128 rot = ((w >> k) | (w << (n - k))) & full;          /* bit j = x_{j+k} */
        int e = pop128(w ^ rot);
        if (e & 1) fail("odd number of sign changes");
        r |= (uint64_t)((e >> 1) & 1) << (k - 1);
    }
    return r;
}
/* psd at k = 1..m from the DFT definition */
static void psd_row(u128 w, double *out) {
    for (int k = 1; k <= m; k++) {
        double re = 0, im = 0;
        for (int j = 0; j < n; j++) { int x = xval(w, j); re += x * CS[j][k]; im += x * SN[j][k]; }
        out[k - 1] = re * re + im * im;
    }
}

/* ---- GF(2) linear algebra on vectors of m bits (bit i-1 is coordinate i) */
static int mu(long long i) { i %= n; if (i < 0) i += n; return (int)(i <= m ? i : n - i); }
static uint64_t M1row[64];           /* row k-1 */
static uint64_t LK[64]; static int nLK;   /* basis of the left kernel {l : l M1 = 0} */
static uint64_t RK[64]; static int nRK;   /* basis of the kernel {t : M1 t = 0} */
static uint64_t SOLV[64];            /* t = xor of SOLV[k] over bits k of r solves M1 t = r when solvable */
static inline uint64_t mulM1(uint64_t t) {
    uint64_t r = 0;
    for (int k = 0; k < m; k++) r |= (uint64_t)__builtin_parityll(M1row[k] & t) << k;
    return r;
}
static void linalg_init(void) {
    int inv2 = (n + 1) / 2;
    for (int k = 1; k <= m; k++) {
        int a = mu(k), b = mu((long long)k * inv2);
        uint64_t row = 0;
        if (a) row ^= 1ULL << (a - 1);
        if (b) row ^= 1ULL << (b - 1);
        M1row[k - 1] = row;
    }
    /* Gauss-Jordan on [M1 | I] by rows: after it, rows rank.. of the identity
       part span the left kernel, and the pivot structure gives SOLV */
    uint64_t a[64], id[64]; int piv[64], rank = 0;
    for (int k = 0; k < m; k++) { a[k] = M1row[k]; id[k] = 1ULL << k; }
    for (int c = 0; c < m; c++) {
        int pr = -1;
        for (int r = rank; r < m; r++) if ((a[r] >> c) & 1) { pr = r; break; }
        if (pr < 0) continue;
        uint64_t x = a[pr]; a[pr] = a[rank]; a[rank] = x; x = id[pr]; id[pr] = id[rank]; id[rank] = x;
        for (int r = 0; r < m; r++) if (r != rank && ((a[r] >> c) & 1)) { a[r] ^= a[rank]; id[r] ^= id[rank]; }
        piv[rank++] = c;
    }
    nLK = m - rank;
    for (int i = 0; i < nLK; i++) LK[i] = id[rank + i];
    for (int b = 0; b < m; b++) {      /* r = e_b: t has t_piv[i] = (id[i] . e_b) */
        uint64_t t = 0;
        for (int i = 0; i < rank; i++) if ((id[i] >> b) & 1) t |= 1ULL << piv[i];
        SOLV[b] = t;
    }
    nRK = 0;
    char isp[64] = {0};
    for (int i = 0; i < rank; i++) isp[piv[i]] = 1;
    for (int f = 0; f < m; f++) {
        if (isp[f]) continue;
        uint64_t v = 1ULL << f;
        for (int i = 0; i < rank; i++) if ((a[i] >> f) & 1) v |= 1ULL << piv[i];
        RK[nRK++] = v;
    }
    /* self-checks */
    for (int i = 0; i < nRK; i++) if (mulM1(RK[i])) fail("kernel vector is not in the kernel");
    for (int i = 0; i < nLK; i++) {
        uint64_t s = 0;      /* l M1: column c is the parity of l & column c */
        for (int c = 0; c < m; c++) {
            int p = 0;
            for (int k = 0; k < m; k++) p ^= (int)(((LK[i] >> k) & 1) & ((M1row[k] >> c) & 1));
            s |= (uint64_t)p << c;
        }
        if (s) fail("left kernel vector is not in the left kernel");
    }
    uint64_t st = 0x1234567ULL;
    for (int it = 0; it < 10000; it++) {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        uint64_t t = st & ((1ULL << m) - 1), r = mulM1(t), s = 0;
        for (int b = 0; b < m; b++) if ((r >> b) & 1) s ^= SOLV[b];
        if (mulM1(s) != r) fail("particular solution of M1 is wrong");
    }
    if (nRK != nLK) fail("rank bookkeeping");
}
static inline uint64_t solveM1(uint64_t r) {
    uint64_t s = 0;
    for (int b = 0; b < m; b++) if ((r >> b) & 1) s ^= SOLV[b];
    return s;
}
static inline int sig_of(uint64_t r) {
    int s = 0;
    for (int i = 0; i < nLK; i++) s |= __builtin_parityll(LK[i] & r) << i;
    return s;
}
static int q; static uint64_t RHO[16];
static inline int cls_of_t(uint64_t t) {
    int c = 0;
    for (int i = 0; i < q; i++) c |= __builtin_parityll(RHO[i] & t) << i;
    return c;
}
/* class of a pair from r = 1 + u_a + u_d is cls(solve(r)); solve is linear and
   rho vanishes on the kernel, so this is labelA(u_a) xor labelD(1 + u_d) */

#define MM 40                         /* largest m handled: n <= 81 */
typedef struct { uint64_t code; int lab, sig, kstar, ties; double cap[MM], thr; } DRow;
static int cmp_u64(const void *x, const void *y) { uint64_t a = *(const uint64_t *)x, b = *(const uint64_t *)y; return a < b ? -1 : a > b; }
static int cmp_drow(const void *x, const void *y) {
    const DRow *a = x, *b = y;
    if (a->sig != b->sig) return a->sig < b->sig ? -1 : 1;
    if (a->lab != b->lab) return a->lab < b->lab ? -1 : 1;
    return a->code < b->code ? -1 : a->code > b->code;
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: pairs_check <dump prefix> <dlist.bin> <threads>\n"); return 2; }
    const char *pre = argv[1];
    omp_set_num_threads(atoi(argv[3]));
    char path[4096];
    snprintf(path, sizeof path, "%s.meta", pre);
    FILE *f = fopen(path, "r"); if (!f) fail("no meta file");
    char key[64]; long long val; int cls = -1, piece = -1, pieces = 1, shift = -1; long long nhalf = 0, plo = -1; q = 0;
    while (fscanf(f, "%63s", key) == 1) {
        if (!strcmp(key, "rho")) { int i; unsigned long long r; if (fscanf(f, "%d %llx", &i, &r) != 2) fail("meta rho"); RHO[i] = r; continue; }
        if (fscanf(f, "%lld", &val) != 1) fail("meta");
        if (!strcmp(key, "n")) n = (int)val;
        else if (!strcmp(key, "qb")) q = (int)val;
        else if (!strcmp(key, "class")) cls = (int)val;
        else if (!strcmp(key, "piece")) piece = (int)val;
        else if (!strcmp(key, "pieces")) pieces = (int)val;
        else if (!strcmp(key, "nhalf")) nhalf = val;
        else if (!strcmp(key, "lo")) plo = val;
        else if (!strcmp(key, "shift")) shift = (int)val;
    }
    fclose(f);
    m = (n - 1) / 2;
    if (n < 5 || m > MM || nhalf != (1LL << (m - 1))) fail("meta: n or nhalf");
    if (cls >= 0 && q == 0) fail("meta: class without class bits");
    for (int j = 0; j < n; j++)
        for (int k = 0; k <= m; k++) {
            long long jk = (long long)j * k % n;
            SN[j][k] = sin(2.0 * M_PI * (double)jk / n);
            CS[j][k] = cos(2.0 * M_PI * (double)jk / n);
        }
    linalg_init();
    for (int i = 0; i < q; i++)
        for (int j = 0; j < nRK; j++)
            if (__builtin_parityll(RHO[i] & RK[j])) fail("a class form does not vanish on the kernel of M1");
    long long hlo = piece >= 0 ? nhalf * piece / pieces : 0, hhi = piece >= 0 ? nhalf * (piece + 1) / pieces : nhalf;
    const uint64_t ones = (1ULL << m) - 1;
    printf("n=%d m=%d: M1 corank %d, unit class %d of %d, A piece %d of %d (half-codes [%lld, %lld))\n",
           n, m, nRK, cls, 1 << q, piece, pieces, hlo, hhi);

    /* ---- D list ---- */
    snprintf(path, sizeof path, "%s", argv[2]);
    f = fopen(path, "rb"); if (!f) fail("no D list");
    long long hdr[6];
    if (fread(hdr, sizeof hdr, 1, f) != 1 || hdr[1] != n) fail("D list header");
    long long nd = hdr[5];
    uint64_t *dcodes = malloc(8 * (size_t)nd);
    if (fread(dcodes, 8, (size_t)nd, f) != (size_t)nd) fail("D list short");
    fclose(f);
    for (long long i = 1; i < nd; i++) if (dcodes[i - 1] >= dcodes[i]) fail("D list not sorted");

    /* ---- pass 1 over the A codes of the piece: per-k maximum cap and the
       signatures of the A rows.  A loose prefilter: psd_a(k) <= 4n - 2 -
       min_D psd_d(k) + 1e-6 is necessary for every pair, and the tables used
       here differ from the DFT by rounding only, so it is applied with an
       extra slack of 1e-4 and the DFT value is recomputed for the survivors. */
    double *dpsd_min = malloc(sizeof(double) * m);
    for (int k = 0; k < m; k++) dpsd_min[k] = 1e300;
    long long d_ceiling_bad = 0;
#pragma omp parallel
    {
        double loc[64], p[64]; long long bad = 0;
        for (int k = 0; k < m; k++) loc[k] = 1e300;
#pragma omp for schedule(static)
        for (long long i = 0; i < nd; i++) {
            psd_row(sym_row(dcodes[i]), p);
            for (int k = 0; k < m; k++) { if (p[k] < loc[k]) loc[k] = p[k]; if (p[k] > 4.0 * n - 3.0 + 1e-6) bad++; }
        }
#pragma omp critical
        { for (int k = 0; k < m; k++) if (loc[k] < dpsd_min[k]) dpsd_min[k] = loc[k]; d_ceiling_bad += bad; }
    }
    /* sine sums S(k) = sum_j a_j sin(2 pi j k / n) of a skew row, by the low
       byte and the high part of the code */
    double (*slo)[64] = calloc(256, sizeof *slo);
    for (int v = 0; v < 256; v++)
        for (int k = 1; k <= m; k++) {
            double s = 0;
            for (int j = 1; j <= 8 && j <= m; j++) s += (((v >> (j - 1)) & 1) ? -1.0 : 1.0) * SN[j][k];
            slo[v][k - 1] = s;
        }
    double capA[64];
    for (int k = 0; k < m; k++) capA[k] = 4.0 * n - 2.0 - dpsd_min[k] + 1e-6 + 1e-4;
    /* survivors of the prefilter, stored compactly as half-codes */
    long long ncand = 0; uint64_t sigmask = 0;   /* bit s set iff some A row has stage-1 signature s */
    uint64_t *acand = NULL; long long acap = 0;
    long long blo = hlo >> 7, bhi = (hhi - 1) >> 7;
#pragma omp parallel
    {
        uint64_t *loc = NULL; long long ln = 0, lcap = 0; uint64_t lsig = 0;
#pragma omp for schedule(dynamic, 64)
        for (long long blk = blo; blk <= bhi; blk++) {
            double sh[64];
            uint64_t yh = (uint64_t)blk << 8;    /* codes 2h, h in the block: bits 8.. from blk */
            for (int k = 1; k <= m; k++) {
                double s = 0;
                for (int j = 9; j <= m; j++) s += (((yh >> (j - 1)) & 1) ? -1.0 : 1.0) * SN[j][k];
                sh[k - 1] = s;
            }
            long long h0 = blk << 7, h1 = h0 + 128;
            if (h0 < hlo) h0 = hlo;
            if (h1 > hhi) h1 = hhi;
            for (long long h = h0; h < h1; h++) {
                uint64_t y = (uint64_t)h << 1;
                const double *sl = slo[y & 255];
                int ok = 1;
                for (int k = 0; k < m && ok; k++) { double s = sh[k] + sl[k]; ok = 1.0 + 4.0 * s * s <= capA[k]; }
                if (!ok) continue;
                if (ln == lcap) { lcap = lcap ? 2 * lcap : 65536; loc = realloc(loc, 8 * (size_t)lcap); }
                loc[ln++] = y;
                lsig |= 1ULL << sig_of(upar(skew_row(y)));
            }
        }
#pragma omp critical
        {
            if (ncand + ln > acap) { acap = (ncand + ln) * 2; acand = realloc(acand, 8 * (size_t)acap); }
            memcpy(acand + ncand, loc, 8 * (size_t)ln); ncand += ln; sigmask |= lsig;
        }
        free(loc);
    }
    qsort(acand, (size_t)ncand, 8, cmp_u64);
    printf("A codes in the piece: %lld; past the loose prefilter: %lld; A signatures seen: %d\n",
           hhi - hlo, ncand, __builtin_popcountll(sigmask));

    /* ---- D rows that can pair with some A row: signature of 1 + u_d among those of the A rows */
    char *dok = calloc((size_t)nd + 1, 1); long long nDok = 0;
#pragma omp parallel for schedule(dynamic, 1024) reduction(+:nDok)
    for (long long i = 0; i < nd; i++) {
        int s = sig_of(upar(sym_row(dcodes[i])) ^ ones);
        if ((sigmask >> s) & 1) { dok[i] = 1; nDok++; }
    }
    DRow *DR = malloc(sizeof(DRow) * (size_t)(nDok + 1)); long long nD = 0;
    long long tie_rows = 0;
#pragma omp parallel for schedule(dynamic, 1024)
    for (long long i = 0; i < nd; i++) {
        if (!dok[i]) continue;
        uint64_t ud = upar(sym_row(dcodes[i])), rd = (ud ^ ones);
        int s = sig_of(rd);
        DRow r; r.code = dcodes[i]; r.sig = s;
        r.lab = cls_of_t(solveM1(rd));
        double psd[64];
        psd_row(sym_row(dcodes[i]), psd);
        int ks = 0;
        for (int k = 1; k < m; k++) if (psd[k] < psd[ks]) ks = k;
        int ties = 0;
        for (int k = 0; k < m; k++) if (k != ks && psd[k] - psd[ks] < 1e-9) ties++;
        r.kstar = ks; r.ties = ties;
        for (int k = 0; k < m; k++) r.cap[k] = 4.0 * n - 2.0 - psd[k] + 1e-6;
        r.thr = (4.0 * n - psd[ks]) / 3.0 - 1e-6;
        long long at;
#pragma omp atomic capture
        at = nD++;
        DR[at] = r;
    }
    qsort(DR, (size_t)nD, sizeof(DRow), cmp_drow);
    for (long long i = 0; i < nD; i++) tie_rows += DR[i].ties > 0;
    /* groups by (sig, label) */
    int ngrp = (1 << nLK) << q;
    long long *gstart = calloc((size_t)ngrp + 1, sizeof(long long));
    for (long long i = 0; i < nD; i++) gstart[(DR[i].sig << q | DR[i].lab) + 1]++;
    for (int g = 0; g < ngrp; g++) gstart[g + 1] += gstart[g];
    printf("D rows in the list: %lld (%lld over the D ceiling 4n-3); with an A signature: %lld; "
           "with psd_d minimal at two frequencies within 1e-9: %lld\n", nd, d_ceiling_bad, nD, tie_rows);
    fflush(stdout);

    /* ---- pass 2: exact pair test.  Pair key: (index of d in DR order) << 32 | index of a in acand */
    uint64_t *pk = NULL; long long npk = 0, pkcap = 0;
    double minmargin = 1e300; uint64_t mm_a = 0, mm_d = 0;
    long long pairs_seen = 0, pass_tie = 0;
    if (nD >= (1LL << 31) || ncand >= (1LL << 32)) fail("too many rows for the pair key");
#pragma omp parallel
    {
        uint64_t *loc = NULL; long long ln = 0, lcap = 0, seen = 0, ptie = 0;
        double lmm = 1e300; uint64_t la = 0, ld = 0;
#pragma omp for schedule(dynamic, 256)
        for (long long ia = 0; ia < ncand; ia++) {
            uint64_t y = acand[ia];
            u128 w = skew_row(y);
            uint64_t ua = upar(w);
            int sa = sig_of(ua), la_ = cls_of_t(solveM1(ua));
            double pa[64];
            psd_row(w, pa);
            for (int sd = 0; sd < (1 << nLK); sd++) {
                if (sd != sa) continue;
                for (int ld_ = 0; ld_ < (1 << q); ld_++) {
                    if (cls >= 0 && (la_ ^ ld_) != cls) continue;
                    int g = sd << q | ld_;
                    for (long long id = gstart[g]; id < gstart[g + 1]; id++) {
                        const DRow *d = &DR[id];
                        seen++;
                        if (pa[d->kstar] < d->thr) continue;
                        int ok = 1;
                        for (int k = 0; k < m; k++) if (pa[k] > d->cap[k]) { ok = 0; break; }
                        if (!ok) continue;
                        double mg = pa[d->kstar] - (d->thr + 1e-6);
                        for (int k = 0; k < m; k++) { double x = (d->cap[k] - 1e-6) - pa[k]; if (x < mg) mg = x; }
                        if (mg < lmm) { lmm = mg; la = y; ld = d->code; }
                        ptie += d->ties > 0;
                        if (ln == lcap) { lcap = lcap ? 2 * lcap : 65536; loc = realloc(loc, 8 * (size_t)lcap); }
                        loc[ln++] = ((uint64_t)id << 32) | (uint64_t)ia;
                    }
                }
            }
        }
#pragma omp critical
        {
            if (npk + ln > pkcap) { pkcap = (npk + ln) * 3 / 2 + 1024; pk = realloc(pk, 8 * (size_t)pkcap); }
            memcpy(pk + npk, loc, 8 * (size_t)ln); npk += ln; pairs_seen += seen; pass_tie += ptie;
            if (lmm < minmargin) { minmargin = lmm; mm_a = la; mm_d = ld; }
        }
        free(loc);
    }
    qsort(pk, (size_t)npk, 8, cmp_u64);
    printf("pairs of the unit tested: %lld; passing the exact test: %lld (%lld with a tied k*)\n", pairs_seen, npk, pass_tie);
    if (npk) printf("smallest margin to the bounds among passing pairs: %.6e (a %llx, d %llx)\n", minmargin,
                    (unsigned long long)mm_a, (unsigned long long)mm_d);
    fflush(stdout);

    /* ---- the engine's pairs, mapped to the same keys */
    snprintf(path, sizeof path, "%s.pairs", pre);
    f = fopen(path, "rb"); if (!f) fail("no pairs file");
    fseek(f, 0, SEEK_END); long long ne = ftell(f) / 8; fseek(f, 0, SEEK_SET);
    if (shift < 0 || plo < 0) fail("meta: no pair record layout");
    uint64_t *ek = malloc(8 * (size_t)(ne + 1));
    /* map d code -> DR index through a sorted copy */
    uint64_t *dsort = malloc(16 * (size_t)(nD + 1));
    for (long long i = 0; i < nD; i++) { dsort[2 * i] = DR[i].code; dsort[2 * i + 1] = (uint64_t)i; }
    qsort(dsort, (size_t)nD, 16, cmp_u64);   /* sorts by the first word: 16-byte records compared on code */
    long long e_outside = 0, e_dup = 0, nek = 0;
    {
        uint64_t buf[4096]; size_t got;
        while ((got = fread(buf, 8, 4096, f)) > 0)
            for (size_t r = 0; r < got; r++) {
                uint64_t dc = buf[r] >> shift, ac = ((buf[r] & ((1ULL << shift) - 1)) + (uint64_t)plo) << 1;
                long long lo = 0, hi = nD;
                while (lo < hi) { long long md = (lo + hi) / 2; if (dsort[2 * md] < dc) lo = md + 1; else hi = md; }
                long long ia_lo = 0, ia_hi = ncand;
                while (ia_lo < ia_hi) { long long md = (ia_lo + ia_hi) / 2; if (acand[md] < ac) ia_lo = md + 1; else ia_hi = md; }
                if (lo >= nD || dsort[2 * lo] != dc || ia_lo >= ncand || acand[ia_lo] != ac) {
                    /* outside the rows considered here: check it is at least in the unit and fails the exact test */
                    u128 w = skew_row(ac); uint64_t ua = upar(w), rd = upar(sym_row(dc)) ^ ones;
                    int in_unit = (ac & 1) == 0 && (long long)(ac >> 1) >= hlo && (long long)(ac >> 1) < hhi &&
                                  sig_of(ua) == sig_of(rd) && (cls < 0 || (cls_of_t(solveM1(ua)) ^ cls_of_t(solveM1(rd))) == cls);
                    if (!in_unit) e_outside++;
                    ek[nek++] = ~0ULL;   /* not an exact pair: counted as extra */
                    continue;
                }
                ek[nek++] = (dsort[2 * lo + 1] << 32) | (uint64_t)ia_lo;
            }
    }
    fclose(f);
    qsort(ek, (size_t)nek, 8, cmp_u64);
    for (long long i = 1; i < nek; i++) if (ek[i] == ek[i - 1] && ek[i] != ~0ULL) e_dup++;
    long long missing = 0, extra = 0, both = 0, i = 0, j = 0;
    double extra_maxexcess = 0; long long extra_inunit_bad = 0;
    while (i < npk || j < nek) {
        if (j < nek && i < npk && pk[i] == ek[j]) { both++; i++; j++; continue; }
        if (j >= nek || (i < npk && pk[i] < ek[j])) {
            if (missing < 10) {
                const DRow *d = &DR[pk[i] >> 32];
                printf("MISSING from the engine: a %llx d %llx (d ties %d)\n", (unsigned long long)acand[pk[i] & 0xffffffffULL],
                       (unsigned long long)d->code, d->ties);
            }
            missing++; i++; continue;
        }
        /* an engine pair that fails the exact test: how far beyond the bounds */
        if (ek[j] != ~0ULL) {
            const DRow *d = &DR[ek[j] >> 32];
            uint64_t y = acand[ek[j] & 0xffffffffULL];
            u128 w = skew_row(y); uint64_t ua = upar(w);
            if (sig_of(ua) != d->sig || (cls >= 0 && (cls_of_t(solveM1(ua)) ^ d->lab) != cls)) extra_inunit_bad++;
            double pa[64]; psd_row(w, pa);
            double ex = (d->thr + 1e-6) - pa[d->kstar];
            for (int k = 0; k < m; k++) { double x = pa[k] - (d->cap[k] - 1e-6); if (x > ex) ex = x; }
            if (ex > extra_maxexcess) extra_maxexcess = ex;
        }
        extra++; j++;
    }
    printf("engine pairs: %lld (%lld duplicated, %lld outside the unit, %lld of the rest not in the unit's class/signature)\n",
           ne, e_dup, e_outside, extra_inunit_bad);
    /* optional: engine output lines (A B C D words); each solution's pair must pass the exact test here */
    long long sol_n = 0, sol_ok = 0;
    if (argc > 4) {
        f = fopen(argv[4], "r"); if (!f) fail("no solutions file");
        char wd[4][160];
        while (fscanf(f, "%159s %159s %159s %159s", wd[0], wd[1], wd[2], wd[3]) == 4) {
            uint64_t ac = 0, dc = 0;
            for (int j = 1; j <= m; j++) if (wd[0][j] == '-') ac |= 1ULL << (j - 1);
            for (int j = 0; j <= m; j++) if (wd[3][j] == '-') dc |= 1ULL << j;
            sol_n++;
            long long lo = 0, hi = nD;
            while (lo < hi) { long long md = (lo + hi) / 2; if (dsort[2 * md] < dc) lo = md + 1; else hi = md; }
            long long al = 0, ah = ncand;
            while (al < ah) { long long md = (al + ah) / 2; if (acand[md] < ac) al = md + 1; else ah = md; }
            int ok = 0;
            if (lo < nD && dsort[2 * lo] == dc && al < ncand && acand[al] == ac) {
                uint64_t key = (dsort[2 * lo + 1] << 32) | (uint64_t)al;
                long long a2 = 0, b2 = npk;
                while (a2 < b2) { long long md = (a2 + b2) / 2; if (pk[md] < key) a2 = md + 1; else b2 = md; }
                ok = a2 < npk && pk[a2] == key;
            }
            if (ok) sol_ok++;
            else printf("SOLUTION pair not passing the exact test: a %llx d %llx\n", (unsigned long long)ac, (unsigned long long)dc);
        }
        fclose(f);
        printf("solutions whose (a, d) passes the exact test: %lld of %lld\n", sol_ok, sol_n);
    }
    printf("RESULT pairs_exact=%lld engine_pairs=%lld common=%lld missing_from_engine=%lld engine_extra=%lld "
           "extra_max_excess=%.4f min_margin=%.6e d_ties=%lld pass_with_tie=%lld\n",
           npk, ne, both, missing, extra, extra_maxexcess, npk ? minmargin : 0.0, tie_rows, pass_tie);
    return missing || e_dup || e_outside || extra_inunit_bad || sol_ok != sol_n ? 1 : 0;
}
