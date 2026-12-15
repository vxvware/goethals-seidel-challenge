/* corank_scan.c -- the largest nullity a stage-2 system of a class of
 * patterns can have, by enumerating every pattern of the class.
 *
 *   build: gcc -O3 -march=native -fopenmp corank_scan.c -o corank_scan
 *   run:   ./corank_scan <dump prefix> <threads> <class> [<class> ...]
 *          ./corank_scan <dump prefix> <threads> all
 *          ./corank_scan <dump prefix> <threads> -     (patterns in hex on stdin,
 *                                                       prints "t nullity" for each)
 *
 * A consistent stage-2 system M2(t) beta = g has nullity m - rank M2(t), a
 * number that depends on the pattern t alone, not on (a, d).  So the largest
 * value of m - rank M2(t) over the patterns of a class bounds the nullity of
 * every stage-2 system any unit of that class solves, which is what the
 * engine's nullity cap (MAXFREE = 20: a system is capped iff its nullity
 * exceeds 20) is compared with.
 *
 * M2(t) is built here from the paper's definitions (best_matrix_73.tex,
 * equation stage2): row k is the sum over j in R_k with sigma_j = sigma_{j+k}
 * of e_mu(j) + e_mu(j+k) (unknowns beta_1..beta_m; the constants coming from
 * beta_0 = 0 and beta_{-j} = beta_j + 1 only move the right side).  Since
 * [sigma_j = sigma_{j+k}] = 1 + sigma_j + sigma_{j+k} over F_2 for nonzero j and
 * j+k, M2(t) = M2(0) + sum_i t_i D_i with fixed matrices D_i; that identity is
 * checked on random patterns against the direct build.  The scan walks the
 * patterns of a class in Gray order, four patterns at a time (one per vector
 * lane; a Gray step adds the same matrix to every lane), and computes each
 * rank by Gaussian elimination.  Every 4096th step one lane's rank is
 * recomputed by a second, scalar elimination, and at the end of each walk
 * every lane's matrix is compared with the direct build of its pattern.
 *
 * The patterns of class b are the t with t_1 = 0 (N5) and rho_i . t = b_i,
 * rho_i the class forms read from the meta file of a dump (the only input
 * taken from the engine; their reduced form, top q bits of rho_i equal to bit
 * m-1-i, is checked).  Patterns with t_1 = 1 have the same M2 as t + 1 (the
 * all-ones vector), because complementing sigma off index 0 keeps every
 * equality sigma_j = sigma_{j+k} with j, j+k nonzero (also checked).
 *
 * No code or table of best_hkt2.c is used.
 */
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint64_t v8 __attribute__((vector_size(32)));   /* four lanes: one AVX2 register */
#define LANES 4
#define LANEBITS 2

static int n, m, q;
static uint64_t RHO[16];
static uint64_t M0[64], DI[64][64];      /* M2(0) and D_i, rows over lags k = 1..m */

static void fail(const char *s) { fprintf(stderr, "corank_scan: %s\n", s); exit(2); }
static int mu(long long i) { i %= n; if (i < 0) i += n; return (int)(i <= m ? i : n - i); }

/* direct build of M2(t) from the definition */
static void build_direct(uint64_t t, uint64_t *rows) {
    int half = (n + 1) / 2;
    for (int k = 1; k <= m; k++) {
        int e1 = (n - k) % n, e2 = (int)(((long long)(n - k) * half) % n);
        uint64_t row = 0;
        for (int j = 1; j < n; j++) {
            if (j == e1 || j == e2) continue;
            int p = ((-j - k) % n + n) % n;
            if (j > p) continue;                     /* one index of each orbit {j, -j-k} */
            int a = mu(j), b = mu(j + k);
            int sa = (int)((t >> (a - 1)) & 1), sb = (int)((t >> (b - 1)) & 1);
            if (sa != sb) continue;
            row ^= (1ULL << (a - 1)) ^ (1ULL << (b - 1));
        }
        rows[k - 1] = row;
    }
}
/* scalar rank: insert the rows into a basis indexed by leading bit */
static int rank_of(const uint64_t *rows) {
    uint64_t bas[64]; memset(bas, 0, sizeof bas);
    int r = 0;
    for (int k = 0; k < m; k++) {
        uint64_t x = rows[k];
        while (x) {
            int h = 63 - __builtin_clzll(x);
            if (!bas[h]) { bas[h] = x; r++; break; }
            x ^= bas[h];
        }
    }
    return r;
}
/* rank of four matrices at once: each vector, once reduced by the earlier
   pivots, is either zero or brings a new pivot (its lowest bit), which is then
   cleared from every later vector */
static inline v8 rank8(const v8 *M) {
    v8 w[64], r = {0};
    for (int k = 0; k < m; k++) w[k] = M[k];
    for (int c = 0; c < m; c++) {
        v8 x = w[c], bit = x & (0 - x);
        r -= (v8)(x != 0);
        for (int c2 = c + 1; c2 < m; c2++) w[c2] ^= x & (v8)((w[c2] & bit) != 0);
    }
    return r;
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: corank_scan <dump prefix> <threads> <class>...|all|-\n"); return 2; }
    char path[4096]; snprintf(path, sizeof path, "%s.meta", argv[1]);
    FILE *f = fopen(path, "r"); if (!f) fail("no meta file");
    char key[64]; long long val;
    while (fscanf(f, "%63s", key) == 1) {
        if (!strcmp(key, "rho")) { int i; unsigned long long r; if (fscanf(f, "%d %llx", &i, &r) != 2) fail("meta rho"); RHO[i] = r; continue; }
        if (fscanf(f, "%lld", &val) != 1) fail("meta");
        if (!strcmp(key, "n")) n = (int)val; else if (!strcmp(key, "qb")) q = (int)val;
    }
    fclose(f);
    m = (n - 1) / 2;
    if (m > 63 || q > m - 2) fail("n or q out of range");
    omp_set_num_threads(atoi(argv[2]));
    const uint64_t ones = (1ULL << m) - 1;
    for (int i = 0; i < q; i++) {
        uint64_t top = RHO[i] & ~(ones >> q);
        if (top != 1ULL << (m - 1 - i)) fail("class forms are not in reduced form");
    }
    build_direct(0, M0);
    for (int i = 0; i < m; i++) {
        uint64_t r[64]; build_direct(1ULL << i, r);
        for (int k = 0; k < m; k++) DI[i][k] = r[k] ^ M0[k];
    }
    uint64_t st = 0x2545F4914F6CDD1DULL;
    for (int it = 0; it < 20000; it++) {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        uint64_t t = st & ones, a[64], b[64], c[64];
        build_direct(t, a);
        memcpy(b, M0, sizeof(uint64_t) * m);
        for (int i = 0; i < m; i++) if ((t >> i) & 1) for (int k = 0; k < m; k++) b[k] ^= DI[i][k];
        if (memcmp(a, b, sizeof(uint64_t) * m)) fail("M2 is not affine in the pattern");
        build_direct(t ^ ones, c);
        if (memcmp(a, c, sizeof(uint64_t) * m)) fail("M2(t) differs from M2(t + 1)");
        v8 M8[64];
        for (int k = 0; k < m; k++) { M8[k] = (v8){0}; M8[k][it & (LANES - 1)] = a[k]; }
        v8 r8 = rank8(M8);
        if ((int)r8[it & (LANES - 1)] != rank_of(a)) fail("the two eliminations disagree");
    }
    if (!strcmp(argv[3], "-")) {
        unsigned long long t;
        while (scanf("%llx", &t) == 1) {
            uint64_t a[64]; build_direct((uint64_t)t, a);
            printf("%llx %d\n", t, m - rank_of(a));
        }
        return 0;
    }
    /* basis of {t : t_1 = 0, rho . t = 0}: one vector per low bit f = 1..m-q-1 */
    int nb = m - 1 - q;
    uint64_t W[64], DW[64][64];
    for (int s = 0; s < nb; s++) {
        int fbit = s + 1;
        uint64_t w = 1ULL << fbit;
        for (int i = 0; i < q; i++) if ((RHO[i] >> fbit) & 1) w ^= 1ULL << (m - 1 - i);
        for (int i = 0; i < q; i++) if (__builtin_parityll(RHO[i] & w)) fail("basis vector is not in the class space");
        W[s] = w;
        for (int k = 0; k < m; k++) DW[s][k] = 0;
        for (int i = 0; i < m; i++) if ((w >> i) & 1) for (int k = 0; k < m; k++) DW[s][k] ^= DI[i][k];
    }
    if (nb < LANEBITS + 1) fail("too few patterns per class");
    int split = nb - LANEBITS < 10 ? nb - LANEBITS : 10;   /* basis vectors fixed per chunk */
    int inner = nb - LANEBITS - split;                       /* walked in Gray order */
    /* lanes take basis vectors inner+split .. nb-1 */
    int nclass = 0, *classes = malloc(sizeof(int) << (q > 0 ? q : 1));
    if (!strcmp(argv[3], "all")) { for (int b = 0; b < (1 << q); b++) classes[nclass++] = b; }
    else for (int ai = 3; ai < argc; ai++) classes[nclass++] = atoi(argv[ai]);
    printf("n=%d m=%d q=%d: %lld patterns per class (t_1 = 0), %d classes to scan\n", n, m, q, 1LL << nb, nclass);
    fflush(stdout);
    int gmax = 0; long long ghist[65] = {0}; double gtime = 0;
    for (int ci = 0; ci < nclass; ci++) {
        int b = classes[ci];
        if (b < 0 || b >= (1 << q)) fail("class out of range");
        uint64_t p = 0;
        for (int i = 0; i < q; i++) if ((b >> i) & 1) p |= 1ULL << (m - 1 - i);
        uint64_t laneoff[LANES];
        for (int l = 0; l < LANES; l++) {
            laneoff[l] = 0;
            for (int s = 0; s < LANEBITS; s++) if ((l >> s) & 1) laneoff[l] ^= W[inner + split + s];
        }
        long long hist[65] = {0}; int cmax = 0; uint64_t wit = 0;
        double t0 = omp_get_wtime();
#pragma omp parallel
        {
            long long lh[65] = {0}; int lmax = 0; uint64_t lw = 0;
#pragma omp for schedule(dynamic, 1)
            for (long long ch = 0; ch < (1LL << split); ch++) {
                uint64_t t = p;
                for (int s = 0; s < split; s++) if ((ch >> s) & 1) t ^= W[inner + s];
                v8 M[64];
                for (int l = 0; l < LANES; l++) {
                    uint64_t a[64]; build_direct(t ^ laneoff[l], a);
                    for (int k = 0; k < m; k++) M[k][l] = a[k];
                }
                for (long long g = 0; g < (1LL << inner); g++) {
                    if (g) {
                        int s = __builtin_ctzll((uint64_t)g);
                        t ^= W[s];
                        for (int k = 0; k < m; k++) M[k] ^= DW[s][k];
                    }
                    v8 r = rank8(M);
                    for (int l = 0; l < LANES; l++) {
                        int c = m - (int)r[l];
                        lh[c]++;
                        if (c > lmax) { lmax = c; lw = t ^ laneoff[l]; }
                    }
                    if (!(g & 4095)) {
                        int l = (int)((g >> 12) & (LANES - 1));
                        uint64_t a[64];
                        for (int k = 0; k < m; k++) a[k] = M[k][l];
                        if (rank_of(a) != (int)r[l]) fail("the two eliminations disagree");
                    }
                }
                for (int l = 0; l < LANES; l++) {         /* the walk ends at a known pattern */
                    uint64_t a[64]; build_direct(t ^ laneoff[l], a);
                    for (int k = 0; k < m; k++) if (a[k] != M[k][l]) fail("incremental matrix drifted");
                }
            }
#pragma omp critical
            {
                for (int c = 0; c <= m; c++) hist[c] += lh[c];
                if (lmax > cmax) { cmax = lmax; wit = lw; }
            }
        }
        long long tot = 0; for (int c = 0; c <= m; c++) { tot += hist[c]; ghist[c] += hist[c]; }
        if (tot != (1LL << nb)) fail("pattern count");
        double dt = omp_get_wtime() - t0; gtime += dt;
        printf("class %d: max nullity %d (pattern %llx), %.1fs; histogram", b, cmax, (unsigned long long)wit, dt);
        for (int c = 0; c <= m; c++) if (hist[c]) printf(" %d:%lld", c, hist[c]);
        printf("\n");
        fflush(stdout);
        if (cmax > gmax) gmax = cmax;
    }
    printf("RESULT classes=%d patterns=%lld max_nullity=%d seconds=%.0f histogram", nclass, (long long)nclass << nb, gmax, gtime);
    for (int c = 0; c <= m; c++) if (ghist[c]) printf(" %d:%lld", c, ghist[c]);
    printf("\n");
    return 0;
}
