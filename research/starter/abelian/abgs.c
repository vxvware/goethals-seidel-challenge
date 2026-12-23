/* abgs.c: exhaustive search for Goethals-Seidel quadruples with symmetric or skew blocks
   over an arbitrary abelian group G of odd order n <= 63.

   Patterns: ssss (Williamson type), ksss (good type), kkss (G type); skew blocks first.
   A block is a +-1 function x on G with x(0) = +1 and x(-g) = e x(g), e = +1 (symmetric)
   or -1 (skew).  Condition: the four periodic autocorrelations sum to zero at every g != 0.

   Method (the two-known-rows mod-4 linearisation of Holzmann, Kharaghani, Tayfeh-Rezaie,
   rederived here for a general abelian group of odd order; C and D are always symmetric):
     A runs over the orbit minima, under Aut(G), of the rows of the first class,
     B over the rows of the second class (with orbit minimum >= A when both classes agree),
     pairs failing PSD_A + PSD_B <= 4n at some character are dropped,
     stage 1: PAF_C(s) + PAF_D(s) = R(s) read modulo 8 fixes t_u = c_u d_u for u = s/2,
     stage 2: with d = t c the equations become sum over E_s of c_g c_{g+s} = (R(s)-2)/4,
              E_s the orbits {g, -g-s} with t_g = t_{g+s}; modulo 4 this is linear over GF(2)
              in the bits of c.  Every solution of the linear system is checked exactly.
   Nothing is capped: the whole affine solution space is enumerated for every pair.

   Element index: g = sum_i coord_i * prod_{j<i} M[j] (first factor varies fastest).
   Output: one line per solution found, four rows as strings of + and -, in element order.

   Build: gcc -O3 -march=native -fopenmp -o abgs abgs.c -lm
   Run:   abgs PATTERN M1,M2,... OUTFILE [threads [mitm]]   (mitm: check mode, plain pair-table join)                                   */
#define _GNU_SOURCE
#include <immintrin.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXN 63
#define MAXH 31
#define MAXAUT 12000
#define QMAX 250

static int K, M[8], N, H, NCH;
static uint8_t ADD[MAXN][MAXN], NEG[MAXN];
static int PIDX[MAXN], PSGN[MAXN], REP[MAXH + 1], HALF[MAXN];
static int NAUT;
static uint8_t (*PHI)[MAXN];
static float PSDT[2][4][256][32]; /* kind, chunk, byte, character */
static uint32_t *ACT[2];          /* kind: [naut][4][256] */
static int NACT[2];
static int HU[MAXH + 1];
static uint32_t DT[MAXH + 1][4][256], MT[MAXH + 1][4][256];
static double LIMIT;
static int SAMPLE; /* ABGS_SAMPLE=k keeps a 2^-k sample of the rows: cost probe only */

typedef struct {
    int kind, rs;
    size_t n, cap;
    uint32_t *code, *omin;
    uint8_t *psdq; /* 32 per row */
    int8_t *paf;   /* 32 per row */
} cls_t;

static int coord(int g, int i) {
    for (int j = 0; j < i; j++) g /= M[j];
    return g % M[i];
}

static void build_group(void) {
    N = 1;
    for (int i = 0; i < K; i++) N *= M[i];
    if (N > MAXN || N % 2 == 0) { fprintf(stderr, "need odd n <= %d\n", MAXN); exit(1); }
    H = (N - 1) / 2;
    NCH = (H + 7) / 8;
    for (int g = 0; g < N; g++)
        for (int h = 0; h < N; h++) {
            int r = 0, mul = 1;
            for (int i = 0; i < K; i++) { r += ((coord(g, i) + coord(h, i)) % M[i]) * mul; mul *= M[i]; }
            ADD[g][h] = (uint8_t)r;
        }
    for (int g = 0; g < N; g++)
        for (int h = 0; h < N; h++)
            if (ADD[g][h] == 0) NEG[g] = (uint8_t)h;
    int cnt = 0;
    PIDX[0] = 0; PSGN[0] = 1;
    char seen[MAXN] = {0};
    for (int g = 1; g < N; g++) {
        if (seen[g]) continue;
        cnt++;
        REP[cnt] = g;
        PIDX[g] = PIDX[NEG[g]] = cnt;
        PSGN[g] = 1; PSGN[NEG[g]] = -1;
        seen[g] = seen[NEG[g]] = 1;
    }
    if (cnt != H) { fprintf(stderr, "pair count\n"); exit(1); }
    for (int s = 0; s < N; s++)
        for (int h = 0; h < N; h++)
            if (ADD[h][h] == s) HALF[s] = h;
}

static void build_aut(void) {
    PHI = malloc(sizeof(*PHI) * MAXAUT);
    NAUT = 0;
    long total = 1;
    for (int i = 0; i < K; i++) total *= N;
    int gen[8], mul = 1;
    for (int i = 0; i < K; i++) { gen[i] = mul; mul *= M[i]; }
    (void)gen;
    for (long t = 0; t < total; t++) {
        int img[8]; long tt = t;
        for (int i = 0; i < K; i++) { img[i] = (int)(tt % N); tt /= N; }
        int ok = 1;
        for (int i = 0; i < K && ok; i++) { /* M[i] * img[i] must vanish */
            int a = 0;
            for (int j = 0; j < M[i]; j++) a = ADD[a][img[i]];
            if (a != 0) ok = 0;
        }
        if (!ok) continue;
        uint8_t phi[MAXN]; char hit[MAXN] = {0};
        for (int g = 0; g < N && ok; g++) {
            int a = 0;
            for (int i = 0; i < K; i++)
                for (int j = 0; j < coord(g, i); j++) a = ADD[a][img[i]];
            phi[g] = (uint8_t)a;
            if (hit[a]) ok = 0;
            hit[a] = 1;
        }
        if (!ok) continue;
        if (NAUT == MAXAUT) { fprintf(stderr, "too many automorphisms\n"); exit(1); }
        memcpy(PHI[NAUT++], phi, MAXN);
    }
}

/* action of the automorphisms on H-bit codes, per kind; identical actions are merged */
static void build_act(int kind) {
    uint32_t (*dst)[MAXH + 1] = malloc(sizeof(*dst) * NAUT); /* dst[a][b]: dest mask of source pair b (1..H) */
    uint32_t *flip = malloc(sizeof(uint32_t) * NAUT);
    int na = 0;
    for (int a = 0; a < NAUT; a++) {
        uint32_t d[MAXH + 1]; uint32_t f = 0;
        memset(d, 0, sizeof d);
        for (int u = 1; u <= H; u++) { /* new x'(rep u) = x(phi(rep u)) */
            int src = PHI[a][REP[u]];
            d[PIDX[src]] |= 1u << (u - 1);
            if (kind == 1 && PSGN[src] < 0) f |= 1u << (u - 1);
        }
        int dup = 0;
        for (int b = 0; b < na && !dup; b++)
            if (flip[b] == f && memcmp(dst[b], d, sizeof d) == 0) dup = 1;
        if (dup) continue;
        memcpy(dst[na], d, sizeof d); flip[na] = f; na++;
    }
    NACT[kind] = na;
    ACT[kind] = malloc(sizeof(uint32_t) * (size_t)na * 4 * 256);
    for (int a = 0; a < na; a++)
        for (int c = 0; c < 4; c++)
            for (int v = 0; v < 256; v++) {
                uint32_t m = (c == 0) ? flip[a] : 0;
                for (int b = 0; b < 8; b++)
                    if (((v >> b) & 1) && c * 8 + b < H) m ^= dst[a][c * 8 + b + 1];
                ACT[kind][((size_t)a * 4 + c) * 256 + v] = m;
            }
    free(dst); free(flip);
}

static inline uint32_t orbmin(int kind, uint32_t code) {
    uint32_t best = code;
    const uint32_t *T = ACT[kind];
    int na = NACT[kind];
    for (int a = 0; a < na; a++, T += 1024) {
        uint32_t r = T[code & 255] ^ T[256 + ((code >> 8) & 255)] ^ T[512 + ((code >> 16) & 255)] ^ T[768 + (code >> 24)];
        if (r < best) best = r;
    }
    return best;
}

static void build_psd(void) {
    for (int kind = 0; kind < 2; kind++)
        for (int c = 0; c < 4; c++)
            for (int v = 0; v < 256; v++)
                for (int h = 1; h <= 32; h++) {
                    double acc = 0;
                    if (h <= H)
                        for (int b = 0; b < 8; b++) {
                            int u = c * 8 + b + 1;
                            if (u > H) continue;
                            double th = 0;
                            for (int i = 0; i < K; i++)
                                th += (double)coord(REP[h], i) * coord(REP[u], i) / M[i];
                            th *= 2 * M_PI;
                            double w = 2 * (kind == 0 ? cos(th) : sin(th));
                            acc += ((v >> b) & 1) ? -w : w;
                        }
                    PSDT[kind][c][v][h - 1] = (float)acc;
                }
}

static inline void psd_of(int kind, uint32_t code, float *out) {
    const float *t0 = PSDT[kind][0][code & 255], *t1 = PSDT[kind][1][(code >> 8) & 255];
    const float *t2 = PSDT[kind][2][(code >> 16) & 255], *t3 = PSDT[kind][3][code >> 24];
    for (int h = 0; h < 32; h++) {
        float f = t0[h] + t1[h] + t2[h] + t3[h];
        out[h] = (kind == 0) ? (1 + f) * (1 + f) : 1 + f * f;
    }
}

static void expand(int kind, uint32_t code, int8_t *x) {
    x[0] = 1;
    for (int g = 1; g < N; g++) {
        int v = ((code >> (PIDX[g] - 1)) & 1) ? -1 : 1;
        if (kind == 1 && PSGN[g] < 0) v = -v;
        x[g] = (int8_t)v;
    }
}

static void paf_of(const int8_t *x, int8_t *out) {
    for (int v = 1; v <= 32; v++) {
        int s = 0;
        if (v <= H) {
            const uint8_t *ad = ADD[REP[v]];
            for (int g = 0; g < N; g++) s += x[g] * x[ad[g]];
        }
        out[v - 1] = (int8_t)s;
    }
}

static void cls_push(cls_t *c, uint32_t code, const float *psd, int want_omin) {
    if (c->n == c->cap) {
        c->cap = c->cap ? c->cap * 2 : 4096;
        c->code = realloc(c->code, c->cap * 4);
        c->omin = realloc(c->omin, c->cap * 4);
        c->psdq = realloc(c->psdq, c->cap * 32);
        c->paf = realloc(c->paf, c->cap * 32);
        if (!c->code || !c->omin || !c->psdq || !c->paf) { fprintf(stderr, "out of memory\n"); exit(1); }
    }
    size_t i = c->n++;
    c->code[i] = code;
    c->omin[i] = 0;
    (void)want_omin;
    double sc = QMAX / (LIMIT + 0.01);
    for (int h = 0; h < 32; h++) c->psdq[i * 32 + h] = (h < H) ? (uint8_t)floor(psd[h] * sc) : 0;
    int8_t x[MAXN];
    expand(c->kind, code, x);
    paf_of(x, c->paf + i * 32);
}

/* all rows of one kind and row sum under the PSD ceiling */
static void build_class(cls_t *c) {
    uint64_t top = 1ULL << H;
    for (uint64_t code = 0; code < top; code++) {
        if (c->kind == 0 && 1 + 2 * (H - 2 * __builtin_popcountll(code)) != c->rs) continue;
        if (SAMPLE && (((code * 0x9E3779B97F4A7C15ULL) >> 40) & ((1u << SAMPLE) - 1))) continue; /* probe mode, not a census */
        float psd[32];
        psd_of(c->kind, (uint32_t)code, psd);
        float mx = 0;
        for (int h = 0; h < H; h++) if (psd[h] > mx) mx = psd[h];
        if (mx > LIMIT + 1e-3) continue;
        cls_push(c, (uint32_t)code, psd, 0);
    }
    #pragma omp parallel for schedule(dynamic, 4096)
    for (size_t i = 0; i < c->n; i++) c->omin[i] = orbmin(c->kind, c->code[i]);
}

static void build_solve_tables(void) {
    for (int v = 1; v <= H; v++) {
        int s = REP[v];
        HU[v] = PIDX[HALF[s]];
        int uj[MAXH], wj[MAXH], nj = 0;
        char seen[MAXN] = {0};
        for (int g = 0; g < N; g++) {
            int g2 = NEG[ADD[g][s]]; /* -g-s */
            if (seen[g] || g2 == g) continue;
            seen[g] = seen[g2] = 1;
            uj[nj] = PIDX[g]; wj[nj] = PIDX[ADD[g][s]]; nj++;
        }
        if (nj != H) { fprintf(stderr, "orbit count\n"); exit(1); }
        for (int c = 0; c < 4; c++)
            for (int val = 0; val < 256; val++) {
                uint32_t d = 0, m = 0;
                for (int b = 0; b < 8; b++) {
                    if (!((val >> b) & 1)) continue;
                    int idx = c * 8 + b; /* tau bit idx <-> pair idx+1 ; orbit bit idx <-> orbit idx */
                    if (idx >= H) continue;
                    for (int j = 0; j < H; j++)
                        if ((uj[j] == idx + 1) != (wj[j] == idx + 1)) d ^= 1u << j;
                    uint32_t mm = 0;
                    if (uj[idx]) mm ^= 1u << (uj[idx] - 1);
                    if (wj[idx]) mm ^= 1u << (wj[idx] - 1);
                    m ^= mm;
                }
                DT[v][c][val] = d; MT[v][c][val] = m;
            }
    }
}

static inline uint32_t lut4(const uint32_t T[4][256], uint32_t x) {
    return T[0][x & 255] ^ T[1][(x >> 8) & 255] ^ T[2][(x >> 16) & 255] ^ T[3][x >> 24];
}

typedef struct {
    uint64_t pairs, psdpass, bad1, bad2, incons, cands, sols, nulh[MAXH + 2];
} stat_t;

static FILE *OUT;
static const char *PAT;

static void emit(int kA, uint32_t a, int kB, uint32_t b, uint32_t c, uint32_t d) {
    int8_t x[4][MAXN];
    expand(kA, a, x[0]); expand(kB, b, x[1]); expand(0, c, x[2]); expand(0, d, x[3]);
    char line[4 * (MAXN + 1) + 2]; int p = 0;
    for (int r = 0; r < 4; r++) {
        for (int g = 0; g < N; g++) line[p++] = x[r][g] > 0 ? '+' : '-';
        line[p++] = r < 3 ? ' ' : '\n';
    }
    line[p] = 0;
    #pragma omp critical
    { fputs(line, OUT); fflush(OUT); }
}

/* S[v-1] = PAF_A + PAF_B at lag REP[v].  Returns number of solutions emitted. */
static int solve(const int8_t *S, int kA, uint32_t ca, int kB, uint32_t cb, stat_t *st) {
    uint32_t tau = 0;
    int rho[MAXH + 1];
    for (int v = 1; v <= H; v++) {
        int q = (-S[v - 1] - 2) / 2;
        if ((-S[v - 1] - 2) & 3) { st->bad1++; return 0; }
        if (((2 * H - q) >> 1) & 1) tau |= 1u << (HU[v] - 1);
        rho[v] = q / 2;
    }
    uint64_t row[MAXH];
    uint32_t full = (H == 32) ? ~0u : ((1u << H) - 1);
    for (int v = 1; v <= H; v++) {
        uint32_t e = ~lut4(DT[v], tau) & full;
        int ec = __builtin_popcount(e);
        if ((ec - rho[v]) & 1) { st->bad2++; return 0; }
        uint64_t rhs = (uint64_t)(((ec - rho[v]) >> 1) & 1);
        row[v - 1] = (uint64_t)lut4(MT[v], e) | (rhs << 32);
    }
    int piv[MAXH], rank = 0;
    uint32_t pivmask = 0;
    for (int col = 0; col < H; col++) {
        int pr = -1;
        for (int r = rank; r < H; r++) if ((row[r] >> col) & 1) { pr = r; break; }
        if (pr < 0) continue;
        uint64_t t = row[pr]; row[pr] = row[rank]; row[rank] = t;
        for (int r = 0; r < H; r++) if (r != rank && ((row[r] >> col) & 1)) row[r] ^= row[rank];
        piv[rank++] = col; pivmask |= 1u << col;
    }
    for (int r = rank; r < H; r++) if (row[r] >> 32) { st->incons++; return 0; }
    int nul = H - rank;
    st->nulh[nul]++;
    uint32_t part = 0, basis[MAXH];
    for (int r = 0; r < rank; r++) if (row[r] >> 32) part |= 1u << piv[r];
    int nb = 0;
    for (int f = 0; f < H; f++) {
        if ((pivmask >> f) & 1) continue;
        uint32_t vec = 1u << f;
        for (int r = 0; r < rank; r++) if ((row[r] >> f) & 1) vec |= 1u << piv[r];
        basis[nb++] = vec;
    }
    int found = 0;
    uint64_t tot = 1ULL << nul;
    uint32_t gam = part;
    for (uint64_t it = 0; it < tot; it++) {
        if (it) gam ^= basis[__builtin_ctzll(it)];
        st->cands++;
        int8_t c[MAXN], d[MAXN];
        expand(0, gam, c); expand(0, gam ^ tau, d);
        int ok = 1;
        for (int v = 1; v <= H && ok; v++) {
            const uint8_t *ad = ADD[REP[v]];
            int s = 0;
            for (int g = 0; g < N; g++) s += c[g] * c[ad[g]] + d[g] * d[ad[g]];
            if (s != -S[v - 1]) ok = 0;
        }
        if (ok) { emit(kA, ca, kB, cb, gam, gam ^ tau); found++; st->sols++; }
    }
    return found;
}

static void run_combo(cls_t *A, cls_t *B, int same, stat_t *gst, int threads) {
    size_t nA = 0;
    for (size_t i = 0; i < A->n; i++) if (A->code[i] == A->omin[i]) nA++;
    fprintf(stderr, "combo A(kind %d, sum %d): %zu rows, %zu orbit minima; B(kind %d, sum %d): %zu rows; same=%d\n",
            A->kind, A->rs, A->n, nA, B->kind, B->rs, B->n, same);
    double t0 = omp_get_wtime();
    size_t done = 0;
    #pragma omp parallel num_threads(threads)
    {
        stat_t st; memset(&st, 0, sizeof st);
        const __m256i lim = _mm256_set1_epi8((char)QMAX);
        #pragma omp for schedule(dynamic, 8)
        for (size_t i = 0; i < A->n; i++) {
            if (A->code[i] != A->omin[i]) continue;
            uint32_t ca = A->code[i];
            __m256i qa = _mm256_loadu_si256((const __m256i *)(A->psdq + i * 32));
            __m256i pa = _mm256_loadu_si256((const __m256i *)(A->paf + i * 32));
            for (size_t j = 0; j < B->n; j++) {
                if (same && B->omin[j] < ca) continue;
                st.pairs++;
                __m256i qb = _mm256_loadu_si256((const __m256i *)(B->psdq + j * 32));
                __m256i over = _mm256_subs_epu8(_mm256_adds_epu8(qa, qb), lim);
                if (!_mm256_testz_si256(over, over)) continue;
                st.psdpass++;
                int8_t S[32];
                _mm256_storeu_si256((__m256i *)S, _mm256_add_epi8(pa, _mm256_loadu_si256((const __m256i *)(B->paf + j * 32))));
                solve(S, A->kind, ca, B->kind, B->code[j], &st);
            }
            #pragma omp critical
            {
                done++;
                if (done % 2000 == 0)
                    fprintf(stderr, "  A %zu/%zu  %.0f s\n", done, nA, omp_get_wtime() - t0);
            }
        }
        #pragma omp critical
        {
            gst->pairs += st.pairs; gst->psdpass += st.psdpass; gst->bad1 += st.bad1; gst->bad2 += st.bad2;
            gst->incons += st.incons; gst->cands += st.cands; gst->sols += st.sols;
            for (int k = 0; k <= H; k++) gst->nulh[k] += st.nulh[k];
        }
    }
    fprintf(stderr, "  combo done in %.1f s\n", omp_get_wtime() - t0);
}


/* ---- check mode: plain meet in the middle on exact PAF vectors, no linearisation ---- */
typedef struct { uint64_t h; uint32_t i, j; } ent_t;
static inline uint64_t vhash(const int8_t *v) {
    uint64_t w[4]; memcpy(w, v, 32);
    uint64_t h = w[0] * 0x9E3779B97F4A7C15ULL;
    h = (h ^ (h >> 29)) + w[1]; h *= 0xBF58476D1CE4E5B9ULL;
    h = (h ^ (h >> 31)) + w[2]; h *= 0x94D049BB133111EBULL;
    h = (h ^ (h >> 30)) + w[3]; h *= 0xD6E8FEB86659FD93ULL;
    h ^= h >> 32;
    return h ? h : 1;
}
static void run_mitm(cls_t *A, cls_t *B, cls_t *C, cls_t *D, stat_t *gst, int threads) {
    int sameL = (A == B), sameR = (C == D);
    const __m256i lim = _mm256_set1_epi8((char)QMAX);
    double t0 = omp_get_wtime();
    size_t cap = 1 << 16, cnt = 0;
    ent_t *tmp = malloc(cap * sizeof(ent_t));
    for (size_t i = 0; i < A->n; i++) {
        if (A->code[i] != A->omin[i]) continue;
        __m256i qa = _mm256_loadu_si256((const __m256i *)(A->psdq + i * 32));
        __m256i pa = _mm256_loadu_si256((const __m256i *)(A->paf + i * 32));
        for (size_t j = 0; j < B->n; j++) {
            if (sameL && B->omin[j] < A->code[i]) continue;
            __m256i over = _mm256_subs_epu8(_mm256_adds_epu8(qa, _mm256_loadu_si256((const __m256i *)(B->psdq + j * 32))), lim);
            if (!_mm256_testz_si256(over, over)) continue;
            int8_t S[32];
            _mm256_storeu_si256((__m256i *)S, _mm256_add_epi8(pa, _mm256_loadu_si256((const __m256i *)(B->paf + j * 32))));
            if (cnt == cap) { cap *= 2; tmp = realloc(tmp, cap * sizeof(ent_t)); if (!tmp) { fprintf(stderr, "oom\n"); exit(1); } }
            tmp[cnt].h = vhash(S); tmp[cnt].i = (uint32_t)i; tmp[cnt].j = (uint32_t)j; cnt++;
        }
    }
    size_t tsz = 1; while (tsz < 2 * cnt + 16) tsz <<= 1;
    ent_t *tab = calloc(tsz, sizeof(ent_t));
    if (!tab) { fprintf(stderr, "oom\n"); exit(1); }
    for (size_t k = 0; k < cnt; k++) {
        size_t p = tmp[k].h & (tsz - 1);
        while (tab[p].h) p = (p + 1) & (tsz - 1);
        tab[p] = tmp[k];
    }
    free(tmp);
    fprintf(stderr, "mitm sums A %d B %d C %d D %d: left pairs %zu (%.0f s)\n", A->rs, B->rs, C->rs, D->rs, cnt, omp_get_wtime() - t0);
    uint64_t rp = 0, probes = 0, sols = 0;
    #pragma omp parallel for schedule(dynamic, 64) num_threads(threads) reduction(+:rp, probes, sols)
    for (size_t i = 0; i < C->n; i++) {
        __m256i qc = _mm256_loadu_si256((const __m256i *)(C->psdq + i * 32));
        __m256i pc = _mm256_loadu_si256((const __m256i *)(C->paf + i * 32));
        for (size_t j = sameR ? i : 0; j < D->n; j++) {
            rp++;
            __m256i over = _mm256_subs_epu8(_mm256_adds_epu8(qc, _mm256_loadu_si256((const __m256i *)(D->psdq + j * 32))), lim);
            if (!_mm256_testz_si256(over, over)) continue;
            int8_t T[32];
            _mm256_storeu_si256((__m256i *)T, _mm256_sub_epi8(_mm256_setzero_si256(),
                                _mm256_add_epi8(pc, _mm256_loadu_si256((const __m256i *)(D->paf + j * 32)))));
            uint64_t h = vhash(T);
            probes++;
            for (size_t p = h & (tsz - 1); tab[p].h; p = (p + 1) & (tsz - 1)) {
                if (tab[p].h != h) continue;
                int ok = 1;
                for (int v = 0; v < H; v++)
                    if (A->paf[(size_t)tab[p].i * 32 + v] + B->paf[(size_t)tab[p].j * 32 + v] != T[v]) ok = 0;
                if (ok) { emit(A->kind, A->code[tab[p].i], B->kind, B->code[tab[p].j], C->code[i], D->code[j]); sols++; }
            }
        }
    }
    free(tab);
    gst->pairs += rp; gst->psdpass += probes; gst->sols += sols;
    fprintf(stderr, "  right pairs %llu probes %llu solutions %llu (%.0f s)\n", (unsigned long long)rp, (unsigned long long)probes,
            (unsigned long long)sols, omp_get_wtime() - t0);
}

static cls_t CL[2][64]; static int NCL[2];
static cls_t *get_class(int kind, int rs) {
    for (int j = 0; j < NCL[kind]; j++) if (CL[kind][j].rs == rs) return &CL[kind][j];
    cls_t *f = &CL[kind][NCL[kind]++];
    f->kind = kind; f->rs = rs;
    double t0 = omp_get_wtime();
    build_class(f);
    fprintf(stderr, "class kind %d sum %d: %zu rows (%.1f s)\n", kind, rs, f->n, omp_get_wtime() - t0);
    return f;
}

static int signed_sum(int r) { return ((r - N) % 4 == 0) ? r : -r; }

static void mitm_main(void) {
    stat_t gst; memset(&gst, 0, sizeof gst);
    int thr = omp_get_max_threads();
    if (!strcmp(PAT, "ssss")) {
        for (int a = 1; a * a <= 4 * N; a += 2) for (int b = 1; b <= a; b += 2) for (int c = 1; c <= b; c += 2) for (int d = 1; d <= c; d += 2)
            if (a * a + b * b + c * c + d * d == 4 * N)
                run_mitm(get_class(0, signed_sum(a)), get_class(0, signed_sum(b)), get_class(0, signed_sum(c)), get_class(0, signed_sum(d)), &gst, thr);
    } else if (!strcmp(PAT, "ksss")) {
        for (int a = 1; a * a <= 4 * N; a += 2) for (int b = 1; b <= a; b += 2) for (int c = 1; c <= b; c += 2)
            if (1 + a * a + b * b + c * c == 4 * N)
                run_mitm(get_class(1, 1), get_class(0, signed_sum(a)), get_class(0, signed_sum(b)), get_class(0, signed_sum(c)), &gst, thr);
    } else {
        for (int a = 1; a * a <= 4 * N; a += 2) for (int b = 1; b <= a; b += 2)
            if (2 + a * a + b * b == 4 * N)
                run_mitm(get_class(1, 1), get_class(1, 1), get_class(0, signed_sum(a)), get_class(0, signed_sum(b)), &gst, thr);
    }
    fprintf(stderr, "mitm right pairs %llu probes %llu solutions %llu\nDONE\n", (unsigned long long)gst.pairs,
            (unsigned long long)gst.psdpass, (unsigned long long)gst.sols);
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: abgs ssss|ksss|kkss M1,M2,.. out [threads]\n"); return 1; }
    PAT = argv[1];
    K = 0;
    for (char *p = strtok(argv[2], ","); p; p = strtok(NULL, ",")) M[K++] = atoi(p);
    int threads = argc > 4 ? atoi(argv[4]) : 2;
    omp_set_num_threads(threads);
    if (getenv("ABGS_SAMPLE")) SAMPLE = atoi(getenv("ABGS_SAMPLE"));
    build_group();
    LIMIT = 4.0 * N;
    build_aut();
    build_act(0); build_act(1);
    build_psd();
    build_solve_tables();
    fprintf(stderr, "n=%d H=%d |Aut|=%d actions sym=%d skew=%d pattern=%s%s\n", N, H, NAUT, NACT[0], NACT[1], PAT, SAMPLE ? " SAMPLED PROBE, NOT A CENSUS" : "");
    OUT = fopen(argv[3], "w");
    if (!OUT) { perror("out"); return 1; }
    if (argc > 5 && !strcmp(argv[5], "mitm")) { mitm_main(); fclose(OUT); return 0; }
    stat_t gst; memset(&gst, 0, sizeof gst);
    int combos[64][2], nc = 0; /* (rA, rB) absolute values, deduplicated */
    int kA, kB;
    if (!strcmp(PAT, "ssss")) {
        kA = 0; kB = 0;
        for (int a = 1; a * a <= 4 * N; a += 2)
            for (int b = 1; b <= a; b += 2)
                for (int c = 1; c <= b; c += 2)
                    for (int d = 1; d <= c; d += 2)
                        if (a * a + b * b + c * c + d * d == 4 * N) {
                            int dup = 0;
                            for (int i = 0; i < nc; i++) if (combos[i][0] == a && combos[i][1] == b) dup = 1;
                            if (!dup) { combos[nc][0] = a; combos[nc][1] = b; nc++; }
                            fprintf(stderr, "row sums %d %d %d %d\n", a, b, c, d);
                        }
    } else if (!strcmp(PAT, "ksss")) {
        kA = 1; kB = 0;
        for (int a = 1; a * a <= 4 * N; a += 2)
            for (int b = 1; b <= a; b += 2)
                for (int c = 1; c <= b; c += 2)
                    if (1 + a * a + b * b + c * c == 4 * N) {
                        int dup = 0;
                        for (int i = 0; i < nc; i++) if (combos[i][1] == a) dup = 1;
                        if (!dup) { combos[nc][0] = 1; combos[nc][1] = a; nc++; }
                        fprintf(stderr, "row sums 1 %d %d %d\n", a, b, c);
                    }
    } else if (!strcmp(PAT, "kkss")) {
        kA = 1; kB = 1;
        for (int a = 1; a * a <= 4 * N; a += 2)
            for (int b = 1; b <= a; b += 2)
                if (2 + a * a + b * b == 4 * N) {
                    if (!nc) { combos[0][0] = 1; combos[0][1] = 1; nc = 1; }
                    fprintf(stderr, "row sums 1 1 %d %d\n", a, b);
                }
    } else { fprintf(stderr, "unknown pattern\n"); return 1; }
    if (!nc) fprintf(stderr, "no row-sum decomposition: no solutions\n");
    cls_t cl[2][64]; int ncl[2] = {0, 0}; /* cache of classes per kind, keyed by signed row sum */
    memset(cl, 0, sizeof cl);
    for (int i = 0; i < nc; i++) {
        cls_t *pc[2];
        for (int side = 0; side < 2; side++) {
            int kind = side ? kB : kA;
            int rs = kind == 1 ? 1 : signed_sum(combos[i][side]);
            cls_t *f = NULL;
            for (int j = 0; j < ncl[kind]; j++) if (cl[kind][j].rs == rs) f = &cl[kind][j];
            if (!f) {
                f = &cl[kind][ncl[kind]++];
                f->kind = kind; f->rs = rs;
                double t0 = omp_get_wtime();
                build_class(f);
                fprintf(stderr, "class kind %d sum %d: %zu rows (%.1f s)\n", kind, rs, f->n, omp_get_wtime() - t0);
            }
            pc[side] = f;
        }
        run_combo(pc[0], pc[1], pc[0] == pc[1], &gst, threads);
    }
    fclose(OUT);
    fprintf(stderr, "pairs %llu psdpass %llu bad1 %llu bad2 %llu inconsistent %llu candidates %llu solutions %llu\n",
            (unsigned long long)gst.pairs, (unsigned long long)gst.psdpass, (unsigned long long)gst.bad1,
            (unsigned long long)gst.bad2, (unsigned long long)gst.incons, (unsigned long long)gst.cands,
            (unsigned long long)gst.sols);
    fprintf(stderr, "nullity histogram:");
    for (int k = 0; k <= H; k++) if (gst.nulh[k]) fprintf(stderr, " %d:%llu", k, (unsigned long long)gst.nulh[k]);
    fprintf(stderr, "\nDONE\n");
    return 0;
}
