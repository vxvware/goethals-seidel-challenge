/* wt4.c: the enumeration of wt3.c (circulant Williamson-type quadruples, n <= 40) with bounded memory.
   Same mathematics and the same exact tests as wt3.c; what changes is the bookkeeping:
     pass 0   streams all sequences, stores the "wildcard" ones (some frequency class zero or tiny) and
              histograms the key of the others ("generic": no wildcard class);
     wildcard x wildcard pairs are joined in memory as in wt3.c;
     pass b   (b = 1..K) streams all sequences again and keeps the generic ones whose key lies in bin b
              (plus a margin TAU above it); generic x generic pairs are found inside clusters of equal keys,
              each pair in the bin of its smaller key; generic x wildcard pairs are found by probing the sorted
              restricted keys of every wildcard group, each generic sequence in the bin that holds its key.
   Everything a pair test needs (row sum, PSD, second key) is recomputed from the code when wanted.
   Quadruples: join of the amicable pairs on the exact PAF-sum vector, four exact cross tests.

   Build: gcc -O3 -march=native -fopenmp -o wt4 wt4.c -lm
   Run:   wt4 n out.txt [threads]      WT_BINCAP=max generic sequences per bin (default 40000000)
          WT_PAIRDIR=dir keeps the amicable pairs in 64 files in dir (removed at the end); WT_CHUNK, WT_PAIRCAP tune memory */
#define _GNU_SOURCE
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>

#define MAXN 40
#define MAXC 8
#define TAU 1e-6
#define CONDMIN 1e-7
#define NHIST 65536

static int N, NK, NCL, CLS_OF[MAXN], KTOP, THREADS;
static double TR[5][256][MAXN / 2 + 1], TI[5][256][MAXN / 2 + 1];
static double W1R[MAXN], W1I[MAXN], W2R[MAXN], W2I[MAXN];
static uint64_t FULL;
static double KRANGE;
static char SQ2[4 * MAXN + 1];

typedef struct { int keep; uint8_t mask; int rs; double s1[MAXC], s2[MAXC]; uint8_t psdq[24]; } info_t;
typedef struct { uint64_t code; uint8_t mask; double s1[MAXC]; } wrec_t;
typedef struct { double key, key2; uint64_t code; } grec_t;
typedef struct { uint64_t h, a, b; } pr_t;
typedef struct { double key; uint32_t idx; } kv_t;

static int gcd(int a, int b) { return b ? gcd(b, a % b) : a; }
static inline uint64_t rotl(uint64_t x, int t) { return t ? ((x << t) | (x >> (N - t))) & FULL : x; }
static int amicable(uint64_t x, uint64_t y) {
    for (int t = 1; 2 * t < N; t++)
        if (__builtin_popcountll(x ^ rotl(y, t)) != __builtin_popcountll(x ^ rotl(y, N - t))) return 0;
    return 1;
}
static void paf_of(uint64_t code, int8_t *out) {
    memset(out, 0, 24);
    for (int k = 1; k <= NK; k++) out[k - 1] = (int8_t)(N - 2 * __builtin_popcountll(code ^ rotl(code, k)));
}
static inline uint64_t vhash(const int8_t *v) {
    uint64_t w[3]; memcpy(w, v, 24);
    uint64_t h = w[0] * 0x9E3779B97F4A7C15ULL;
    h = (h ^ (h >> 29)) + w[1]; h *= 0xBF58476D1CE4E5B9ULL;
    h = (h ^ (h >> 27)) + w[2]; h *= 0xD6E8FEB86659FD93ULL;
    h ^= h >> 31; h *= 0x94D049BB133111EBULL; h ^= h >> 32;
    return h;
}

static void setup(void) {
    FULL = (1ULL << N) - 1;
    NK = N / 2;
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
    KTOP = (N % 2) ? NK : NK - 1;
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
    KRANGE = 2.0 * KTOP + 1;
    for (int m = 0; m <= 4 * N; m++) SQ2[m] = 0;
    for (int a = N % 2; a * a <= 4 * N; a += 2)
        for (int b = N % 2; a * a + b * b <= 4 * N; b += 2) SQ2[a * a + b * b] = 1;
}

/* everything about one sequence; full = 0 stops after the keep decision and the first key */
static void eval(uint64_t code, info_t *o, int full) {
    double lim = 4.0 * N + 1e-6, sc = 250.0 / (4.0 * N + 0.01);
    double win = (N % 2 ? 2 * M_PI / N : 4 * M_PI / N) / 2, delta = 1e-6;
    int ctop = CLS_OF[1];
    double re[MAXN / 2 + 1], im[MAXN / 2 + 1], psd[MAXN / 2 + 1];
    const double *r0 = TR[0][code & 255], *r1 = TR[1][(code >> 8) & 255], *r2 = TR[2][(code >> 16) & 255], *r3 = TR[3][(code >> 24) & 255], *r4 = TR[4][code >> 32];
    const double *i0 = TI[0][code & 255], *i1 = TI[1][(code >> 8) & 255], *i2 = TI[2][(code >> 16) & 255], *i3 = TI[3][(code >> 24) & 255], *i4 = TI[4][code >> 32];
    double mx = 0;
    for (int k = 0; k <= NK; k++) {
        re[k] = r0[k] + r1[k] + r2[k] + r3[k] + r4[k]; im[k] = i0[k] + i1[k] + i2[k] + i3[k] + i4[k];
        psd[k] = re[k] * re[k] + im[k] * im[k];
        if (k && psd[k] > mx) mx = psd[k];
    }
    o->keep = 0;
    if (mx > lim) return;
    uint8_t mask = 0;
    for (int k = 1; k <= KTOP; k++) if (psd[k] < CONDMIN) mask |= (uint8_t)(1 << CLS_OF[k]);
    if (!((mask >> ctop) & 1)) {
        double ang = 2 * atan2(im[1], re[1]);
        ang = fmod(ang, 2 * M_PI); if (ang < 0) ang += 2 * M_PI;
        if (ang > win + delta && ang < 2 * M_PI - delta) return;
    }
    o->keep = 1; o->mask = mask; o->rs = N - 2 * __builtin_popcountll(code);
    for (int c = 0; c < MAXC; c++) o->s1[c] = o->s2[c] = 0;
    for (int k = 1; k <= KTOP; k++) {
        int c = CLS_OF[k];
        if ((mask >> c) & 1) continue;
        double ur = (re[k] * re[k] - im[k] * im[k]) / psd[k], ui = 2 * re[k] * im[k] / psd[k];
        o->s1[c] += W1R[k] * ur + W1I[k] * ui; o->s2[c] += W2R[k] * ur + W2I[k] * ui;
    }
    if (!full) return;
    memset(o->psdq, 0, 24);
    for (int k = 1; k <= NK; k++) o->psdq[k - 1] = (uint8_t)floor(psd[k] * sc);
}

static pr_t *L;
static size_t NL, CAPL;
static uint64_t CAND, AMI;

#define NBUCK 64
static const char *PAIRDIR; /* WT_PAIRDIR: keep the amicable pairs in 64 files there instead of in memory */
static FILE *BF[NBUCK];
static pr_t *BBUF[NBUCK];
static size_t BN[NBUCK];
#define BCAP 16384

static void push_pair(uint64_t a, uint64_t b) {
    int8_t pa[24], pb[24], v[24], w[24];
    paf_of(a, pa); paf_of(b, pb);
    for (int k = 0; k < 24; k++) { v[k] = (int8_t)(pa[k] + pb[k]); w[k] = (int8_t)-v[k]; }
    uint64_t h = vhash(v);
    if (PAIRDIR) { /* key shared by a pair and its possible partners: the lesser hash of v and -v */
        uint64_t hn = vhash(w), key = h < hn ? h : hn;
        int bk = (int)(key >> 58);
        #pragma omp critical(pairs)
        {
            if (!BBUF[bk]) { BBUF[bk] = malloc(BCAP * sizeof(pr_t)); if (!BBUF[bk]) { fprintf(stderr, "oom (pair buffer)\n"); exit(1); } }
            BBUF[bk][BN[bk]].h = key; BBUF[bk][BN[bk]].a = a; BBUF[bk][BN[bk]].b = b; BN[bk]++;
            if (BN[bk] == BCAP) {
                if (fwrite(BBUF[bk], sizeof(pr_t), BCAP, BF[bk]) != BCAP) { fprintf(stderr, "write error (pairs)\n"); exit(1); }
                BN[bk] = 0;
            }
            NL++;
        }
        return;
    }
    #pragma omp critical(pairs)
    {
        if (NL == CAPL) { /* WT_PAIRCAP reserves the table once (untouched pages cost nothing), so it never doubles */
            CAPL = CAPL ? CAPL * 2 : (getenv("WT_PAIRCAP") ? (size_t)atol(getenv("WT_PAIRCAP")) : (size_t)1 << 20);
            L = realloc(L, CAPL * sizeof(pr_t)); if (!L) { fprintf(stderr, "oom (pairs)\n"); exit(1); }
        }
        L[NL].h = h; L[NL].a = a; L[NL].b = b; NL++;
    }
}
/* cheap filters on a candidate pair, then the exact amicability test */
static inline void test_pair(uint64_t a, const info_t *x, uint64_t b, const info_t *y) {
    int rem = 4 * N - x->rs * x->rs - y->rs * y->rs;
    if (rem < 0 || !SQ2[rem]) return;
    for (int k = 0; k < NK; k++) if (x->psdq[k] + y->psdq[k] > 250) return;
    #pragma omp atomic
    CAND++;
    if (!amicable(a, b)) return;
    #pragma omp atomic
    AMI++;
    push_pair(a, b);
}

static wrec_t *WR;
static size_t NW, CAPW;
static uint64_t HIST[NHIST];
static size_t WCNT[1 << MAXC];
static kv_t *WKEY[1 << MAXC]; /* per wildcard mask: restricted keys (classes outside the mask), sorted */
static int cmp_kv(const void *a, const void *b) { double x = ((const kv_t *)a)->key, y = ((const kv_t *)b)->key; return (x > y) - (x < y); }
static int cmp_g(const void *a, const void *b) { double x = ((const grec_t *)a)->key, y = ((const grec_t *)b)->key; return (x > y) - (x < y); }
static int cmp_pr(const void *a, const void *b) { uint64_t x = ((const pr_t *)a)->h, y = ((const pr_t *)b)->h; return (x > y) - (x < y); }

static inline int hbin(double key) {
    int b = (int)((key + KRANGE) / (2 * KRANGE) * NHIST);
    return b < 0 ? 0 : (b >= NHIST ? NHIST - 1 : b);
}

static uint64_t pass0(void) {
    uint64_t top = 1ULL << (N - 1), nblk = (top + 65535) >> 16, ngen = 0;
    #pragma omp parallel num_threads(THREADS)
    {
        uint64_t *h = calloc(NHIST, sizeof(uint64_t));
        wrec_t *loc = NULL; size_t nl = 0, cl = 0; uint64_t g = 0;
        #pragma omp for schedule(dynamic, 16)
        for (uint64_t b = 0; b < nblk; b++) {
            uint64_t hi = (b + 1) << 16; if (hi > top) hi = top;
            for (uint64_t c = b << 16; c < hi; c++) {
                info_t o; eval(c << 1, &o, 0);
                if (!o.keep) continue;
                if (o.mask) {
                    if (!loc) { cl = 1 << 16; loc = malloc(cl * sizeof(wrec_t)); if (!loc) { fprintf(stderr, "oom\n"); exit(1); } }
                    if (nl == cl) { /* flush: fixed local buffer, shared table grows by a quarter */
                        #pragma omp critical(wild)
                        {
                            if (NW + nl > CAPW) { CAPW = (NW + nl) + (NW + nl) / 4 + (1 << 20); WR = realloc(WR, CAPW * sizeof(wrec_t)); if (!WR) { fprintf(stderr, "oom\n"); exit(1); } }
                            memcpy(WR + NW, loc, nl * sizeof(wrec_t)); NW += nl;
                        }
                        nl = 0;
                    }
                    loc[nl].code = c << 1; loc[nl].mask = o.mask; memcpy(loc[nl].s1, o.s1, sizeof o.s1); nl++;
                } else {
                    double key = 0; for (int i = 0; i < NCL; i++) key += o.s1[i];
                    h[hbin(key)]++; g++;
                }
            }
        }
        #pragma omp critical
        {
            for (int i = 0; i < NHIST; i++) HIST[i] += h[i];
            ngen += g;
            #pragma omp critical(wild)
            {
                if (NW + nl > CAPW) { CAPW = (NW + nl) + (NW + nl) / 4 + (1 << 20); WR = realloc(WR, CAPW * sizeof(wrec_t)); if (!WR) { fprintf(stderr, "oom\n"); exit(1); } }
                if (nl) memcpy(WR + NW, loc, nl * sizeof(wrec_t));
                NW += nl;
            }
        }
        free(h); free(loc);
    }
    return ngen;
}

static void wild_joins(void) {
    int nm = 1 << NCL;
    for (size_t i = 0; i < NW; i++) WCNT[WR[i].mask]++;
    size_t fill[1 << MAXC]; memset(fill, 0, sizeof fill);
    for (int m = 1; m < nm; m++) if (WCNT[m]) { WKEY[m] = malloc(WCNT[m] * sizeof(kv_t)); fprintf(stderr, "  wildcard mask %d: %zu sequences\n", m, WCNT[m]); }
    for (size_t i = 0; i < NW; i++) {
        int m = WR[i].mask; double key = 0;
        for (int c = 0; c < NCL; c++) if (!((m >> c) & 1)) key += WR[i].s1[c];
        WKEY[m][fill[m]].key = key; WKEY[m][fill[m]].idx = (uint32_t)i; fill[m]++;
    }
    for (int m = 1; m < nm; m++) if (WCNT[m]) qsort(WKEY[m], WCNT[m], sizeof(kv_t), cmp_kv);
    /* wildcard x wildcard, restricted to the classes outside both masks */
    kv_t *kv = malloc((NW + 1) * sizeof(kv_t));
    for (int p = 1; p < nm; p++) {
        if (!WCNT[p]) continue;
        for (int q = p; q < nm; q++) {
            if (!WCNT[q]) continue;
            int M = p | q;
            for (size_t t = 0; t < WCNT[q]; t++) {
                uint32_t idx = WKEY[q][t].idx; double key = 0;
                for (int c = 0; c < NCL; c++) if (!((M >> c) & 1)) key += WR[idx].s1[c];
                kv[t].key = key; kv[t].idx = idx;
            }
            qsort(kv, WCNT[q], sizeof(kv_t), cmp_kv);
            #pragma omp parallel for schedule(dynamic, 64) num_threads(THREADS)
            for (size_t t = 0; t < WCNT[p]; t++) {
                uint32_t i = WKEY[p][t].idx;
                double key = 0;
                for (int c = 0; c < NCL; c++) if (!((M >> c) & 1)) key += WR[i].s1[c];
                size_t lo = 0, hi = WCNT[q];
                while (lo < hi) { size_t mid = (lo + hi) / 2; if (kv[mid].key < key - TAU) lo = mid + 1; else hi = mid; }
                if (lo == WCNT[q] || kv[lo].key > key + TAU) continue;
                info_t x; eval(WR[i].code, &x, 1);
                double k2x = 0; for (int c = 0; c < NCL; c++) if (!((M >> c) & 1)) k2x += x.s2[c];
                for (size_t u = lo; u < WCNT[q] && kv[u].key <= key + TAU; u++) {
                    uint32_t j = kv[u].idx;
                    if (p == q && j < i) continue;
                    info_t y; eval(WR[j].code, &y, 1);
                    double k2y = 0; for (int c = 0; c < NCL; c++) if (!((M >> c) & 1)) k2y += y.s2[c];
                    if (fabs(k2x - k2y) > TAU) continue;
                    test_pair(WR[i].code, &x, WR[j].code, &y);
                }
            }
        }
    }
    free(kv);
}

/* one bin of generic sequences: keys in [lo, hi) are "core"; those in [hi, hi + TAU) are stored as partners */
static void bin_pass(double lo, double hi, int last, size_t expect) {
    uint64_t top = 1ULL << (N - 1), nblk = (top + 65535) >> 16;
    int nm = 1 << NCL;
    size_t NG = 0, CAPG = expect;
    grec_t *G = malloc((CAPG + 1) * sizeof(grec_t)); /* sized from the histogram, so no doubling at the peak */
    if (!G) { fprintf(stderr, "oom (bin)\n"); exit(1); }
    #pragma omp parallel num_threads(THREADS)
    {
        grec_t *loc = NULL; size_t nl = 0, cl = 0;
        #pragma omp for schedule(dynamic, 16)
        for (uint64_t b = 0; b < nblk; b++) {
            uint64_t bhi = (b + 1) << 16; if (bhi > top) bhi = top;
            for (uint64_t c = b << 16; c < bhi; c++) {
                info_t o; eval(c << 1, &o, 0);
                if (!o.keep || o.mask) continue;
                double key = 0, key2 = 0;
                for (int i = 0; i < NCL; i++) { key += o.s1[i]; key2 += o.s2[i]; }
                if (key < lo || (!last && key >= hi + TAU)) continue;
                if (!loc) { cl = 1 << 16; loc = malloc(cl * sizeof(grec_t)); if (!loc) { fprintf(stderr, "oom\n"); exit(1); } }
                if (nl == cl) { /* flush the local buffer */
                    #pragma omp critical(bin)
                    {
                        if (NG + nl > CAPG) { CAPG = (NG + nl) + (NG + nl) / 4; G = realloc(G, (CAPG + 1) * sizeof(grec_t)); if (!G) { fprintf(stderr, "oom (bin)\n"); exit(1); } }
                        memcpy(G + NG, loc, nl * sizeof(grec_t)); NG += nl;
                    }
                    nl = 0;
                }
                loc[nl].key = key; loc[nl].key2 = key2; loc[nl].code = c << 1; nl++;
                if (!last && key >= hi) continue; /* partner only */
                /* generic x wildcard: probe every wildcard group on the classes outside its mask */
                int have = 0; info_t x;
                for (int m = 1; m < nm; m++) {
                    if (!WCNT[m]) continue;
                    double km = 0;
                    for (int i = 0; i < NCL; i++) if (!((m >> i) & 1)) km += o.s1[i];
                    const kv_t *kv = WKEY[m]; size_t l2 = 0, h2 = WCNT[m];
                    while (l2 < h2) { size_t mid = (l2 + h2) / 2; if (kv[mid].key < km - TAU) l2 = mid + 1; else h2 = mid; }
                    for (size_t u = l2; u < WCNT[m] && kv[u].key <= km + TAU; u++) {
                        if (!have) { eval(c << 1, &x, 1); have = 1; }
                        info_t y; eval(WR[kv[u].idx].code, &y, 1);
                        double k2x = 0, k2y = 0;
                        for (int i = 0; i < NCL; i++) if (!((m >> i) & 1)) { k2x += x.s2[i]; k2y += y.s2[i]; }
                        if (fabs(k2x - k2y) > TAU) continue;
                        test_pair(c << 1, &x, WR[kv[u].idx].code, &y);
                    }
                }
            }
        }
        #pragma omp critical(bin)
        {
            if (NG + nl > CAPG) { CAPG = (NG + nl) + (NG + nl) / 4; G = realloc(G, (CAPG + 1) * sizeof(grec_t)); if (!G) { fprintf(stderr, "oom (bin)\n"); exit(1); } }
            if (nl) memcpy(G + NG, loc, nl * sizeof(grec_t));
            NG += nl;
        }
        free(loc);
    }
    qsort(G, NG, sizeof(grec_t), cmp_g);
    /* sorted scan in chunks: the pairs whose smaller key is in the chunk [s, ec), partners up to TAU above it.
       (The first version built one buffer per chain of keys closer than TAU; at high key density a chain is
       the whole bin, so the buffer is now bounded by the chunk length.) */
    size_t biggest = 0, chunk = getenv("WT_CHUNK") ? (size_t)atol(getenv("WT_CHUNK")) : (size_t)1 << 20;
    for (size_t s = 0; s < NG;) {
        size_t ec = s + chunk < NG ? s + chunk : NG, e = ec;
        while (e < NG && G[e].key - G[ec - 1].key <= TAU) e++;
        size_t m = e - s, mc = ec - s;
        if (m > biggest) biggest = m;
        info_t *inf = malloc(m * sizeof(info_t));
        if (!inf) { fprintf(stderr, "oom (chunk of %zu)\n", m); exit(1); }
        #pragma omp parallel for schedule(static) num_threads(THREADS) if (m > 4096)
        for (size_t i = 0; i < m; i++) eval(G[s + i].code, &inf[i], 1);
        #pragma omp parallel for schedule(dynamic, 256) num_threads(THREADS) if (m > 4096)
        for (size_t i = 0; i < mc; i++) {
            if (!last && G[s + i].key >= hi) continue; /* the smaller key of a pair must be core */
            for (size_t j = i; j < m; j++) {
                if (G[s + j].key - G[s + i].key > TAU) break;
                if (fabs(G[s + j].key2 - G[s + i].key2) > TAU) continue;
                test_pair(G[s + i].code, &inf[i], G[s + j].code, &inf[j]);
            }
        }
        free(inf);
        s = ec;
    }
    fprintf(stderr, "  bin [%.6f, %.6f): %zu generic sequences, largest chunk %zu, pairs so far %zu\n", lo, hi, NG, biggest, NL);
    free(G);
}

static void stage_c(FILE *out) {
    qsort(L, NL, sizeof(pr_t), cmp_pr);
    uint64_t sols = 0, probes = 0;
    #pragma omp parallel for schedule(dynamic, 4096) num_threads(THREADS) reduction(+:sols, probes)
    for (size_t e = 0; e < NL; e++) {
        int8_t pa[24], pb[24], w[24];
        paf_of(L[e].a, pa); paf_of(L[e].b, pb);
        for (int k = 0; k < 24; k++) w[k] = (int8_t)-(pa[k] + pb[k]);
        uint64_t h = vhash(w);
        size_t lo = 0, hi = NL;
        while (lo < hi) { size_t mid = (lo + hi) / 2; if (L[mid].h < h) lo = mid + 1; else hi = mid; }
        for (size_t f = lo; f < NL && L[f].h == h; f++) {
            if (f < e) continue;
            probes++;
            int8_t pc[24], pd[24]; int ok = 1;
            paf_of(L[f].a, pc); paf_of(L[f].b, pd);
            for (int k = 0; k < NK && ok; k++) if (pc[k] + pd[k] != w[k]) ok = 0;
            if (!ok) continue;
            if (!amicable(L[e].a, L[f].a) || !amicable(L[e].a, L[f].b) || !amicable(L[e].b, L[f].a) || !amicable(L[e].b, L[f].b)) continue;
            #pragma omp critical(out)
            fprintf(out, "%llx %llx %llx %llx\n", (unsigned long long)L[e].a, (unsigned long long)L[e].b, (unsigned long long)L[f].a, (unsigned long long)L[f].b);
            sols++;
        }
    }
    fprintf(stderr, "stage C: probes %llu, quadruples written %llu\n", (unsigned long long)probes, (unsigned long long)sols);
}

/* disk mode: per bucket, sort by key; inside a run of equal keys test every two entries (and each with itself) */
static void stage_c_disk(FILE *out) {
    uint64_t sols = 0, probes = 0;
    for (int bk = 0; bk < NBUCK; bk++) {
        if (BN[bk] && fwrite(BBUF[bk], sizeof(pr_t), BN[bk], BF[bk]) != BN[bk]) { fprintf(stderr, "write error (pairs)\n"); exit(1); }
        free(BBUF[bk]);
        long bytes = ftell(BF[bk]);
        size_t m = (size_t)bytes / sizeof(pr_t);
        rewind(BF[bk]);
        pr_t *B = malloc((m + 1) * sizeof(pr_t));
        if (!B || fread(B, sizeof(pr_t), m, BF[bk]) != m) { fprintf(stderr, "read error (bucket %d)\n", bk); exit(1); }
        fclose(BF[bk]);
        qsort(B, m, sizeof(pr_t), cmp_pr);
        size_t *start = malloc((m + 1) * sizeof(size_t)); size_t nr = 0;
        for (size_t i = 0; i < m; i++) if (!i || B[i].h != B[i - 1].h) start[nr++] = i;
        start[nr] = m;
        #pragma omp parallel for schedule(dynamic, 256) num_threads(THREADS) reduction(+:sols, probes)
        for (size_t r = 0; r < nr; r++) {
            size_t s0 = start[r], len = start[r + 1] - s0;
            int8_t *vv = malloc(len * 24);
            for (size_t i = 0; i < len; i++) {
                int8_t pa[24], pb[24];
                paf_of(B[s0 + i].a, pa); paf_of(B[s0 + i].b, pb);
                for (int k = 0; k < 24; k++) vv[i * 24 + k] = (int8_t)(pa[k] + pb[k]);
            }
            for (size_t i = 0; i < len; i++)
                for (size_t j = i; j < len; j++) {
                    probes++;
                    int ok = 1;
                    for (int k = 0; k < NK && ok; k++) if (vv[i * 24 + k] + vv[j * 24 + k] != 0) ok = 0;
                    if (!ok) continue;
                    const pr_t *e = &B[s0 + i], *f = &B[s0 + j];
                    if (!amicable(e->a, f->a) || !amicable(e->a, f->b) || !amicable(e->b, f->a) || !amicable(e->b, f->b)) continue;
                    #pragma omp critical(out)
                    fprintf(out, "%llx %llx %llx %llx\n", (unsigned long long)e->a, (unsigned long long)e->b, (unsigned long long)f->a, (unsigned long long)f->b);
                    sols++;
                }
            free(vv);
        }
        free(start); free(B);
        char path[4096]; snprintf(path, sizeof path, "%s/pairs-%02d.bin", PAIRDIR, bk);
        remove(path);
    }
    fprintf(stderr, "stage C (disk buckets): probes %llu, quadruples written %llu\n", (unsigned long long)probes, (unsigned long long)sols);
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: wt4 n out [threads]\n"); return 1; }
    N = atoi(argv[1]);
    if (N < 3 || N > MAXN) { fprintf(stderr, "3 <= n <= %d\n", MAXN); return 1; }
    THREADS = argc > 3 ? atoi(argv[3]) : 2;
    double bincap = getenv("WT_BINCAP") ? atof(getenv("WT_BINCAP")) : 4e7;
    setup();
    PAIRDIR = getenv("WT_PAIRDIR");
    if (PAIRDIR)
        for (int bk = 0; bk < NBUCK; bk++) {
            char path[4096]; snprintf(path, sizeof path, "%s/pairs-%02d.bin", PAIRDIR, bk);
            BF[bk] = fopen(path, "w+b");
            if (!BF[bk]) { perror(path); return 1; }
        }
    double t0 = omp_get_wtime();
    uint64_t ngen = pass0();
    fprintf(stderr, "n=%d classes=%d pass 0: %llu generic and %zu wildcard sequences kept of %llu (%.1f s)\n", N, NCL,
            (unsigned long long)ngen, NW, 1ULL << (N - 1), omp_get_wtime() - t0);
    wild_joins();
    fprintf(stderr, "wildcard joins: candidates %llu, amicable pairs %zu (%.1f s)\n", (unsigned long long)CAND, NL, omp_get_wtime() - t0);
    /* bin edges from the histogram: close a bin when it would exceed the cap */
    static double edges[NHIST + 2]; static size_t expect[NHIST + 2]; int nb = 0; uint64_t acc = 0;
    edges[0] = -KRANGE - 1;
    for (int i = 0; i < NHIST; i++) {
        if (acc && acc + HIST[i] > bincap) { /* partners of this bin lie within two histogram cells above its edge */
            expect[nb] = acc + HIST[i] + (i + 1 < NHIST ? HIST[i + 1] : 0) + 1024;
            edges[++nb] = -KRANGE + (2 * KRANGE) * i / NHIST; acc = 0;
        }
        acc += HIST[i];
    }
    expect[nb] = acc + 1024;
    edges[++nb] = KRANGE + 1;
    fprintf(stderr, "%d bins\n", nb);
    for (int b = 0; b < nb; b++) {
        bin_pass(edges[b], edges[b + 1], b == nb - 1, expect[b]);
        fprintf(stderr, "  bin %d of %d done (%.1f s)\n", b + 1, nb, omp_get_wtime() - t0);
    }
    fprintf(stderr, "pairs: candidates %llu, amicable pairs kept %zu (%.1f s)\n", (unsigned long long)CAND, NL, omp_get_wtime() - t0);
    FILE *out = fopen(argv[2], "w");
    if (!out) { perror("out"); return 1; }
    if (PAIRDIR) stage_c_disk(out); else stage_c(out);
    fclose(out);
    struct rusage ru; getrusage(RUSAGE_SELF, &ru);
    fprintf(stderr, "total %.1f s, peak resident memory %.2f GB\nDONE\n", omp_get_wtime() - t0, ru.ru_maxrss / 1048576.0);
    return 0;
}
