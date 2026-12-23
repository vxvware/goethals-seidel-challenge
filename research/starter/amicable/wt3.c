/* wt3.c: exhaustive enumeration of circulant Williamson-type quadruples of order n <= 40:
   four +-1 sequences a, b, c, d of length n, not necessarily symmetric, with
     (1) PAF_a + PAF_b + PAF_c + PAF_d = 0 at every nonzero shift, and
     (2) pairwise amicability: the cross-correlation of every two of them is symmetric,
         R_xy(t) = R_xy(-t) for all t  (X Y^T = Y X^T for the circulant matrices).

   Method.  With X(k) the DFT of x, (2) for x, y says X(k) conj(Y(k)) is real for every k, i.e. at each k where
   both are nonzero the unit number u_x(k) = X(k)^2 / |X(k)|^2 is the same for x and y.  Whether X(k) vanishes
   depends only on d = n / gcd(n, k), so the frequencies fall into classes, one per divisor d >= 3 of n.
     A  list every sequence with x_0 = +1 and PSD <= 4n.  A common cyclic shift and a common reversal of a
        quadruple turn arg u(1) into +-arg u(1) + (4 pi / n) Z (n even) or (2 pi / n) Z (n odd), so only
        sequences with arg u(1) in a half window are kept (all sequences whose X(1) is zero or tiny are kept).
     B  amicable pairs: sequences are grouped by the set of classes where their spectrum is zero or tiny
        ("wildcard" classes); two groups are joined on a real key, a fixed random linear form in the u_x(k) over
        the classes neither group has as wildcard, by a sorted window search; every candidate pair is then
        tested with exact integer cross-correlations, so the floating-point key only proposes candidates.
     C  quadruples: the amicable pairs are joined on the exact integer vector PAF_x + PAF_y, and the four cross
        pairs are tested exactly.
   Output: one line per quadruple found (four hex codes, bit j set means x_j = -1), each an exact solution.
   Every equivalence class under simultaneous shifts and reversal has a member in the output.

   Build: gcc -O3 -march=native -fopenmp -o wt3 wt3.c -lm      Run: wt3 n out.txt [threads]                 */
#define _GNU_SOURCE
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXN 40
#ifndef MAXC
#define MAXC 8
#endif
#define TAU 1e-6
#define CONDMIN 1e-7

static int N, NK, NCL, CLS_OF[MAXN], KTOP;
static double TR[5][256][MAXN / 2 + 1], TI[5][256][MAXN / 2 + 1];
static double W1R[MAXN], W1I[MAXN], W2R[MAXN], W2I[MAXN];
static uint64_t FULL;
static int NOWINDOW, ALLPAIRS; /* WT_NOWINDOW: no shift normalisation; WT_ALLPAIRS: test every pair exactly */

typedef struct {
    uint64_t code;
    uint8_t mask;
    int8_t rs;
    int8_t paf[24];
    uint8_t psdq[24];
    double s1[MAXC], s2[MAXC];
} rec_t;

static rec_t *R;
static size_t NR;

static int gcd(int a, int b) { return b ? gcd(b, a % b) : a; }
static inline uint64_t rotl(uint64_t x, int t) { return t ? ((x << t) | (x >> (N - t))) & FULL : x; }
/* R_xy(t) = sum_j x_j y_{j+t} */
static inline int xcor(uint64_t x, uint64_t y, int t) { return N - 2 * __builtin_popcountll(x ^ rotl(y, (N - t) % N)); }
static int amicable(uint64_t x, uint64_t y) {
    for (int t = 1; 2 * t < N; t++)
        if (__builtin_popcountll(x ^ rotl(y, t)) != __builtin_popcountll(x ^ rotl(y, N - t))) return 0;
    return 1;
}

static void setup(void) {
    FULL = (1ULL << N) - 1;
    NK = N / 2; /* frequencies 0..NK */
    for (int c = 0; c < 5; c++)
        for (int v = 0; v < 256; v++)
            for (int k = 0; k <= NK; k++) {
                double re = 0, im = 0;
                for (int b = 0; b < 8; b++) {
                    int j = c * 8 + b;
                    if (j >= N) continue;
                    double s = ((v >> b) & 1) ? -1 : 1, th = 2 * M_PI * j * k / N;
                    re += s * cos(th); im += s * sin(th);
                }
                TR[c][v][k] = re; TI[c][v][k] = im;
            }
    int dlist[MAXN], nd = 0;
    for (int d = 3; d <= N; d++) if (N % d == 0) dlist[nd++] = d;
    if (nd > MAXC) { fprintf(stderr, "too many divisor classes\n"); exit(1); }
    NCL = nd;
    KTOP = (N % 2) ? NK : NK - 1; /* frequencies 1..KTOP carry a phase condition */
    for (int k = 1; k <= KTOP; k++) {
        int d = N / gcd(N, k);
        for (int i = 0; i < nd; i++) if (dlist[i] == d) CLS_OF[k] = i;
    }
    uint64_t s = 0x1234567887654321ULL;
    for (int k = 0; k < MAXN; k++) {
        double *w[4] = {&W1R[k], &W1I[k], &W2R[k], &W2I[k]};
        for (int i = 0; i < 4; i++) {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            *w[i] = 0.25 + 0.75 * (double)(s >> 11) / 9007199254740992.0;
        }
    }
}

static int keep_seq(uint64_t code, rec_t *out) {
    double lim = 4.0 * N + 1e-6, sc = 250.0 / (4.0 * N + 0.01);
    double win = (N % 2 ? 2 * M_PI / N : 4 * M_PI / N) / 2, delta = 1e-6;
    int ctop = CLS_OF[1]; /* class of k = 1, i.e. d = n */
    double re[MAXN / 2 + 1], im[MAXN / 2 + 1], psd[MAXN / 2 + 1];
    const double *r0 = TR[0][code & 255], *r1 = TR[1][(code >> 8) & 255], *r2 = TR[2][(code >> 16) & 255], *r3 = TR[3][(code >> 24) & 255], *r4 = TR[4][code >> 32];
    const double *i0 = TI[0][code & 255], *i1 = TI[1][(code >> 8) & 255], *i2 = TI[2][(code >> 16) & 255], *i3 = TI[3][(code >> 24) & 255], *i4 = TI[4][code >> 32];
    double mx = 0;
    for (int k = 0; k <= NK; k++) {
        re[k] = r0[k] + r1[k] + r2[k] + r3[k] + r4[k]; im[k] = i0[k] + i1[k] + i2[k] + i3[k] + i4[k];
        psd[k] = re[k] * re[k] + im[k] * im[k];
        if (k && psd[k] > mx) mx = psd[k];
    }
    if (mx > lim) return 0;
    uint8_t mask = 0;
    for (int k = 1; k <= KTOP; k++) if (psd[k] < CONDMIN) mask |= (uint8_t)(1 << CLS_OF[k]);
    if (!((mask >> ctop) & 1) && !NOWINDOW) {
        double ang = 2 * atan2(im[1], re[1]); /* arg u(1) */
        ang = fmod(ang, 2 * M_PI); if (ang < 0) ang += 2 * M_PI;
        if (ang > win + delta && ang < 2 * M_PI - delta) return 0;
    }
    if (!out) return 1;
    rec_t rc; memset(&rc, 0, sizeof rc);
    rc.code = code; rc.rs = (int8_t)(N - 2 * __builtin_popcountll(code)); rc.mask = mask;
    for (int k = 1; k <= KTOP; k++) {
        int c = CLS_OF[k];
        if ((mask >> c) & 1) continue;
        double ur = (re[k] * re[k] - im[k] * im[k]) / psd[k], ui = 2 * re[k] * im[k] / psd[k];
        rc.s1[c] += W1R[k] * ur + W1I[k] * ui; rc.s2[c] += W2R[k] * ur + W2I[k] * ui;
    }
    for (int k = 1; k <= NK; k++) {
        rc.psdq[k - 1] = (uint8_t)floor(psd[k] * sc);
        rc.paf[k - 1] = (int8_t)(N - 2 * __builtin_popcountll(code ^ rotl(code, k)));
    }
    *out = rc;
    return 1;
}

static void stage_a(int threads) {
    uint64_t top = 1ULL << (N - 1);
    uint64_t nblk = (top + 65535) >> 16;
    uint64_t *bc = calloc(nblk + 1, sizeof(uint64_t));
    #pragma omp parallel for schedule(dynamic, 16) num_threads(threads)
    for (uint64_t b = 0; b < nblk; b++) {
        uint64_t c = 0, hi = (b + 1) << 16; if (hi > top) hi = top;
        for (uint64_t h = b << 16; h < hi; h++) c += keep_seq(h << 1, NULL);
        bc[b + 1] = c;
    }
    for (uint64_t b = 0; b < nblk; b++) bc[b + 1] += bc[b];
    NR = bc[nblk];
    R = malloc((NR + 1) * sizeof(rec_t));
    if (!R) { fprintf(stderr, "oom\n"); exit(1); }
    #pragma omp parallel for schedule(dynamic, 16) num_threads(threads)
    for (uint64_t b = 0; b < nblk; b++) {
        uint64_t p = bc[b], hi = (b + 1) << 16; if (hi > top) hi = top;
        for (uint64_t h = b << 16; h < hi; h++) p += keep_seq(h << 1, &R[p]);
    }
    free(bc);
}

typedef struct { double key; uint32_t idx; } kv_t;
static int cmp_kv(const void *a, const void *b) {
    double x = ((const kv_t *)a)->key, y = ((const kv_t *)b)->key;
    return (x > y) - (x < y);
}
typedef struct { uint64_t h; uint32_t i, j; } pr_t;
static int cmp_pr(const void *a, const void *b) {
    uint64_t x = ((const pr_t *)a)->h, y = ((const pr_t *)b)->h;
    return (x > y) - (x < y);
}
static pr_t *L;
static size_t NL, CAPL;
static char SQ2[4 * MAXN + 1]; /* SQ2[m] = 1 if m is a sum of two squares of integers congruent to n mod 2 */

static inline uint64_t vhash(const int8_t *v) {
    uint64_t w[3]; memcpy(w, v, 24);
    uint64_t h = w[0] * 0x9E3779B97F4A7C15ULL;
    h = (h ^ (h >> 29)) + w[1]; h *= 0xBF58476D1CE4E5B9ULL;
    h = (h ^ (h >> 27)) + w[2]; h *= 0xD6E8FEB86659FD93ULL;
    h ^= h >> 31; h *= 0x94D049BB133111EBULL; h ^= h >> 32;
    return h;
}

static uint64_t CAND, AMI;
static void try_pair(uint32_t i, uint32_t j) {
    const rec_t *x = &R[i], *y = &R[j];
    int rem = 4 * N - x->rs * x->rs - y->rs * y->rs;
    if (rem < 0 || !SQ2[rem]) return;
    for (int k = 0; k < NK; k++) if (x->psdq[k] + y->psdq[k] > 250) return;
    #pragma omp atomic
    CAND++;
    if (!amicable(x->code, y->code)) return;
    #pragma omp atomic
    AMI++;
    int8_t v[24];
    for (int k = 0; k < 24; k++) v[k] = (int8_t)(x->paf[k] + y->paf[k]);
    #pragma omp critical(pairs)
    {
        if (NL == CAPL) { CAPL = CAPL ? CAPL * 2 : 1 << 20; L = realloc(L, CAPL * sizeof(pr_t)); if (!L) { fprintf(stderr, "oom (pairs)\n"); exit(1); } }
        L[NL].h = vhash(v); L[NL].i = i; L[NL].j = j; NL++;
    }
}

/* check mode: every pair of kept sequences is tested exactly; no keys, no wildcard classes */
static void stage_b_all(int threads) {
    for (int m = 0; m <= 4 * N; m++) SQ2[m] = 0;
    for (int a = N % 2; a * a <= 4 * N; a += 2)
        for (int b = N % 2; a * a + b * b <= 4 * N; b += 2) SQ2[a * a + b * b] = 1;
    uint64_t cand = 0, ami = 0;
    #pragma omp parallel for schedule(dynamic, 64) num_threads(threads) reduction(+:cand, ami)
    for (size_t i = 0; i < NR; i++)
        for (size_t j = i; j < NR; j++) {
            const rec_t *x = &R[i], *y = &R[j];
            int rem = 4 * N - x->rs * x->rs - y->rs * y->rs;
            if (rem < 0 || !SQ2[rem]) continue;
            int ok = 1;
            for (int k = 0; k < NK; k++) if (x->psdq[k] + y->psdq[k] > 250) { ok = 0; break; }
            if (!ok) continue;
            cand++;
            if (!amicable(x->code, y->code)) continue;
            ami++;
            int8_t v[24];
            for (int k = 0; k < 24; k++) v[k] = (int8_t)(x->paf[k] + y->paf[k]);
            #pragma omp critical(pairs)
            {
                if (NL == CAPL) { CAPL = CAPL ? CAPL * 2 : 1 << 20; L = realloc(L, CAPL * sizeof(pr_t)); if (!L) { fprintf(stderr, "oom (pairs)\n"); exit(1); } }
                L[NL].h = vhash(v); L[NL].i = (uint32_t)i; L[NL].j = (uint32_t)j; NL++;
            }
        }
    CAND = cand; AMI = ami;
}

static void stage_b(void) {
    for (int m = 0; m <= 4 * N; m++) SQ2[m] = 0;
    for (int a = N % 2; a * a <= 4 * N; a += 2)
        for (int b = N % 2; a * a + b * b <= 4 * N; b += 2) SQ2[a * a + b * b] = 1;
    int nm = 1 << NCL;
    size_t *cnt = calloc(nm + 1, sizeof(size_t));
    for (size_t i = 0; i < NR; i++) cnt[R[i].mask + 1]++;
    for (int m = 0; m < nm; m++) cnt[m + 1] += cnt[m];
    uint32_t *ord = malloc(NR * sizeof(uint32_t));
    size_t *pos = malloc(nm * sizeof(size_t));
    memcpy(pos, cnt, nm * sizeof(size_t));
    for (size_t i = 0; i < NR; i++) ord[pos[R[i].mask]++] = (uint32_t)i;
    for (int m = 0; m < nm; m++) if (cnt[m + 1] > cnt[m]) fprintf(stderr, "  wildcard mask %d: %zu sequences\n", m, cnt[m + 1] - cnt[m]);
    kv_t *kv = malloc(NR * sizeof(kv_t));
    for (int p = 0; p < nm; p++) {
        size_t np = cnt[p + 1] - cnt[p];
        if (!np) continue;
        for (int q = p; q < nm; q++) {
            size_t nq = cnt[q + 1] - cnt[q];
            if (!nq) continue;
            int M = p | q;
            for (size_t t = 0; t < nq; t++) {
                uint32_t idx = ord[cnt[q] + t];
                double key = 0;
                for (int c = 0; c < NCL; c++) if (!((M >> c) & 1)) key += R[idx].s1[c];
                kv[t].key = key; kv[t].idx = idx;
            }
            qsort(kv, nq, sizeof(kv_t), cmp_kv);
            for (size_t t = 0; t < np; t++) {
                uint32_t i = ord[cnt[p] + t];
                double key = 0, key2 = 0;
                for (int c = 0; c < NCL; c++) if (!((M >> c) & 1)) { key += R[i].s1[c]; key2 += R[i].s2[c]; }
                size_t lo = 0, hi = nq;
                while (lo < hi) { size_t mid = (lo + hi) / 2; if (kv[mid].key < key - TAU) lo = mid + 1; else hi = mid; }
                for (size_t u = lo; u < nq && kv[u].key <= key + TAU; u++) {
                    uint32_t j = kv[u].idx;
                    if (p == q && j < i) continue;
                    double k2 = 0;
                    for (int c = 0; c < NCL; c++) if (!((M >> c) & 1)) k2 += R[j].s2[c];
                    if (fabs(k2 - key2) > TAU) continue;
                    try_pair(i, j);
                }
            }
        }
    }
    free(kv); free(ord); free(pos); free(cnt);
}

static void stage_c(FILE *out) {
    qsort(L, NL, sizeof(pr_t), cmp_pr);
    uint64_t sols = 0, probes = 0;
    for (size_t e = 0; e < NL; e++) {
        const rec_t *a = &R[L[e].i], *b = &R[L[e].j];
        int8_t v[24], w[24];
        for (int k = 0; k < 24; k++) { v[k] = (int8_t)(a->paf[k] + b->paf[k]); w[k] = (int8_t)-v[k]; }
        uint64_t h = vhash(w);
        size_t lo = 0, hi = NL;
        while (lo < hi) { size_t mid = (lo + hi) / 2; if (L[mid].h < h) lo = mid + 1; else hi = mid; }
        for (size_t f = lo; f < NL && L[f].h == h; f++) {
            if (f < e) continue;
            probes++;
            const rec_t *c = &R[L[f].i], *d = &R[L[f].j];
            int ok = 1;
            for (int k = 0; k < NK && ok; k++) if (c->paf[k] + d->paf[k] != w[k]) ok = 0;
            if (!ok) continue;
            if (!amicable(a->code, c->code) || !amicable(a->code, d->code) || !amicable(b->code, c->code) || !amicable(b->code, d->code)) continue;
            fprintf(out, "%llx %llx %llx %llx\n", (unsigned long long)a->code, (unsigned long long)b->code, (unsigned long long)c->code, (unsigned long long)d->code);
            sols++;
        }
    }
    fprintf(stderr, "stage C: probes %llu, quadruples written %llu\n", (unsigned long long)probes, (unsigned long long)sols);
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: wt n out [threads]\n"); return 1; }
    N = atoi(argv[1]);
    if (N < 3 || N > MAXN) { fprintf(stderr, "3 <= n <= %d\n", MAXN); return 1; }
    int threads = argc > 3 ? atoi(argv[3]) : 2;
    NOWINDOW = getenv("WT_NOWINDOW") != NULL; ALLPAIRS = getenv("WT_ALLPAIRS") != NULL;
    setup();
    (void)xcor;
    double t0 = omp_get_wtime();
    stage_a(threads);
    fprintf(stderr, "%s%sn=%d classes=%d stage A: %zu sequences kept of %llu (%.1f s)\n", NOWINDOW ? "[no window] " : "",
            ALLPAIRS ? "[all pairs] " : "", N, NCL, NR, 1ULL << (N - 1), omp_get_wtime() - t0);
    if (ALLPAIRS) stage_b_all(threads); else stage_b();
    fprintf(stderr, "stage B: candidates %llu, amicable pairs kept %zu (%.1f s)\n", (unsigned long long)CAND, NL, omp_get_wtime() - t0);
    FILE *out = fopen(argv[2], "w");
    if (!out) { perror("out"); return 1; }
    stage_c(out);
    fclose(out);
    fprintf(stderr, "total %.1f s\nDONE\n", omp_get_wtime() - t0);
    return 0;
}
