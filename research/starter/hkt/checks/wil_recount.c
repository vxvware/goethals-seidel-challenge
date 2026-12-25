/* wil_recount.c -- a second program for the Williamson census at odd n, written from the definitions and sharing no code
 * with hkt_census.c or hkt_solve64.h.
 *
 * A symmetric row x with x_0 = +1 is a code: bit j-1 is set when x_j = x_{n-j} = +1, j = 1..H, H = (n-1)/2.  Its
 * transform is real, X(k) = 2 + 4 sum_{j set} cos(2 pi j k / n), and PSD(k) = X(k)^2.
 *
 * For rows A, B, C, D with x_0 = +1 and n odd, a_j b_j c_j d_j = -1 at every j != 0 (Williamson), so d_j = s_j c_j with
 * s_j = -a_j b_j, and the pattern t (bit set where c_j = d_j) is code(A) xor code(B).  With that, PAF_C + PAF_D
 * = -(PAF_A + PAF_B) reads  sum over the kept lag pairs of c_u c_w = R_k, and c_u c_w = 1 - 2 (x_u xor x_w) for
 * c = 1 - 2x, so x solves a linear system over GF(2); every solution is then checked in integers.
 *
 *   wil_recount census n T          the whole census by this program (small n): classes under the multipliers
 *   wil_recount cover n T plan      rows, class counts and A-block visits of every unit of a plan, and the pairs that the
 *                                   level filter of the engine could lose to float rounding, each solved here
 *   wil_recount complement n T P    pairs with b = -a off position 0, whose systems have full rank, by B piece of P
 *   wil_recount estimate n T g ROWS A B  pairs of group g from ROWS drawn rows of each side, A and B being its row counts
 *   wil_recount unit n T g J j P i S l [plants out]     counters of one unit, by this program; with plants, a list of
 *                                   planted quadruples for the test engine
 *   build: gcc -O3 -march=native -fopenmp -o wil_recount wil_recount.c -lm */
#include <immintrin.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef uint64_t u64;
typedef unsigned __int128 u128;
#define LB 12                       /* low bits enumerated against a float table */
#define VW 40                       /* transform vectors are padded to 40 entries (n <= 81) */
static int N, H, TH;
static double S8[8][256][VW] __attribute__((aligned(64)));   /* 4 sum cos over the set bits of byte b */
static float LF[1 << LB][VW] __attribute__((aligned(64)));
static u64 BIN[64][64];
static void die(const char *m) { fprintf(stderr, "%s\n", m); exit(1); }
static void init(int n) {
    N = n; H = (n - 1) / 2;
    if (!(n & 1) || n < 9 || H > VW) die("odd n from 9 to 81");
    for (int i = 0; i < 64; i++) { BIN[i][0] = 1; for (int j = 1; j < 64; j++) BIN[i][j] = i ? BIN[i - 1][j - 1] + BIN[i - 1][j] : 0; }
    for (int b = 0; b < 8; b++) for (int v = 0; v < 256; v++) for (int k = 0; k < VW; k++) {
        double a = 0;
        for (int i = 0; i < 8; i++) if ((v >> i & 1) && 8 * b + i < H && k < H)
            a += 4.0 * cos(2.0 * M_PI * (double)(((long)(8 * b + i + 1) * (k + 1)) % N) / N);
        S8[b][v][k] = a;
    }
    for (int v = 0; v < 1 << LB; v++) for (int k = 0; k < VW; k++) LF[v][k] = (float)(S8[0][v & 255][k] + S8[1][v >> 8][k]);
}
static inline void xhat(u64 c, double *X) {        /* X(k), k = 1..H, zero padded entries hold 2 */
    for (int k = 0; k < VW; k += 4) {
        __m256d a = _mm256_set1_pd(2.0);
        for (int b = 0; b < 5; b++) a = _mm256_add_pd(a, _mm256_load_pd(&S8[b][c >> (8 * b) & 255][k]));
        _mm256_storeu_pd(X + k, a);
    }
}
static inline double maxpsd(const double *X, double *P) {
    double m = 0;
    for (int k = 0; k < H; k++) { P[k] = X[k] * X[k]; if (P[k] > m) m = P[k]; }
    return m;
}
static u64 unrank(u64 r, int p) {                   /* colex: the r-th code of popcount p in increasing order */
    u64 m = 0;
    for (int i = p; i >= 1; i--) { int c = i - 1; while (BIN[c + 1][i] <= r) c++; m |= 1ULL << c; r -= BIN[c][i]; }
    return m;
}
static u64 rank_of(u64 c) { u64 r = 0; int i = 0; while (c) { int b = __builtin_ctzll(c); r += BIN[b][++i]; c &= c - 1; } return r; }
/* ---- decimations: x'_{sj} = x_j, folded to 1..H */
static int ND; static u64 (*DT)[5][256];
static int gcd(int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; }
static void dec_init(void) {
    ND = 0; DT = malloc(sizeof(*DT) * H);
    for (int s = 2; s <= H; s++) {
        if (gcd(s, N) != 1) continue;
        for (int b = 0; b < 5; b++) for (int v = 0; v < 256; v++) {
            u64 a = 0;
            for (int i = 0; i < 8; i++) if ((v >> i & 1) && 8 * b + i < H) { int q = (8 * b + i + 1) * s % N; if (q > H) q = N - q; a |= 1ULL << (q - 1); }
            DT[ND][b][v] = a;
        }
        ND++;
    }
}
static inline u64 dec(u64 c, int d) { u64 r = 0; for (int b = 0; b < 5; b++) r |= DT[d][b][c >> (8 * b) & 255]; return r; }
static inline int canonical(u64 c) { for (int d = 0; d < ND; d++) if (dec(c, d) < c) return 0; return 1; }
/* ---- integers: PAF of a code, the GF(2) solve, the exact check */
static u128 word(u64 c) { u128 w = 1; for (int j = 1; j <= H; j++) if (c >> (j - 1) & 1) w |= (u128)1 << j | (u128)1 << (N - j); return w; }
static int pop128(u128 x) { return __builtin_popcountll((u64)x) + __builtin_popcountll((u64)(x >> 64)); }
static void paf(u64 c, int *P) {
    u128 w = word(c), full = ((u128)1 << N) - 1;
    for (int k = 1; k <= H; k++) P[k] = N - 2 * pop128(w ^ ((w >> k | w << (N - k)) & full));
}
static uint8_t REPU[64][64], REPW[64][64];           /* lag k: the (N-1)/2 pairs {j, -j-k}, as folded positions (u, w) */
static void rep_init(void) {
    for (int k = 1; k <= H; k++) {
        int nr = 0;
        for (int j = 0; j < N; j++) {
            int jj = ((N - j - k) % N + N) % N;
            if (j >= jj) continue;                   /* j = jj is the fixed point: its product is x_j^2 = 1 */
            int u = j, w = (j + k) % N; if (u > H) u = N - u; if (w > H) w = N - w;
            REPU[k][nr] = (uint8_t)u; REPW[k][nr] = (uint8_t)w; nr++;
        }
        if (nr != H) die("lag pairs");
    }
}
/* All (code C, code D) with PAF_A + PAF_B + PAF_C + PAF_D = 0, given S(k) = PAF_A + PAF_B and the pattern t = [c = d].
   cons: the system is consistent; nul: its nullity; cand: every candidate C of the affine space; returns their number. */
static int solve(const int *S, u64 t, int *cons, int *nul, u64 *cand, int maxc) {
    u64 tt = t << 1 | 1, M[64], rhs[64]; int piv[64], rk = 0;   /* bit j of tt: c_j = d_j; position 0 has c_0 = d_0 */
    for (int k = 1; k <= H; k++) {
        u64 m = 0; int kept = 0;
        for (int r = 0; r < H; r++) { int u = REPU[k][r], w = REPW[k][r]; if ((tt >> u ^ tt >> w) & 1) continue; kept++; m ^= 1ULL << u; m ^= 1ULL << w; }
        /* PAF_C + PAF_D = 2 (1 + 2 sum_kept c_u c_w) = -S */
        int q = -S[k]; if (q & 1) die("odd PAF sum");
        q = q / 2 - 1; if (q & 1) { *cons = 0; *nul = -1; return 0; }
        q /= 2;                                      /* sum_kept c_u c_w = kept - 2 (number of pairs with x_u != x_w) */
        int d = kept - q; if (d & 1) { *cons = 0; *nul = -1; return 0; }
        M[k - 1] = m >> 1; rhs[k - 1] = (u64)(d / 2 & 1);   /* drop x_0 = 0 */
    }
    for (int c = 0; c < H; c++) {
        int p = -1; for (int r = rk; r < H; r++) if (M[r] >> c & 1) { p = r; break; }
        if (p < 0) continue;
        u64 a = M[p]; M[p] = M[rk]; M[rk] = a; a = rhs[p]; rhs[p] = rhs[rk]; rhs[rk] = a;
        for (int r = 0; r < H; r++) if (r != rk && (M[r] >> c & 1)) { M[r] ^= M[rk]; rhs[r] ^= rhs[rk]; }
        piv[rk++] = c;
    }
    *nul = H - rk; *cons = 1;
    for (int r = rk; r < H; r++) if (rhs[r]) { *cons = 0; return 0; }
    if (*nul > 20 || 1 << *nul > maxc) die("nullity above the limit of this program");
    u64 pm = 0; for (int r = 0; r < rk; r++) pm |= 1ULL << piv[r];
    int fr[64], nf = 0; for (int c = 0; c < H; c++) if (!(pm >> c & 1)) fr[nf++] = c;
    int nc = 0;
    for (int s = 0; s < 1 << nf; s++) {
        u64 x = 0; for (int i = 0; i < nf; i++) if (s >> i & 1) x |= 1ULL << fr[i];
        u64 y = x; for (int r = 0; r < rk; r++) if ((__builtin_popcountll(M[r] & x) & 1) ^ (int)rhs[r]) y |= 1ULL << piv[r];
        cand[nc++] = ~y & ((1ULL << H) - 1);         /* code bit set where c = +1, that is x = 0 */
    }
    return nc;
}
/* The same solutions from the matrix in closed form, for the unit mode.  Over GF(2) the number of kept pairs with x_u != x_w at
   lag k is the coefficient of z^k in X T + X^2, where X and T mark the positions with x = 1 and t = 1, so the entry of row k
   and position p is T_{k+p} + T_{k-p} + [2p = k or -k mod n].  The unit mode compares it with solve() on one pair in 1024. */
static inline u128 rotr(u128 w, int s) { return (w >> s | w << (N - s)) & (((u128)1 << N) - 1); }
static int solve_fast(const int *S, u64 t, int *cons, int *nul, u64 *cand, int maxc) {
    u128 w = word(t); const u64 mask = (1ULL << H) - 1; u64 M[64] __attribute__((aligned(32))); int piv[64], rk = 0; u64 bad = 0;
    for (int k = 1; k <= H; k++) {
        int half = k & 1 ? (N - k) / 2 : k / 2;      /* the folded p with 2p = k or -k */
        u64 m = ((u64)rotr(w, k + 1) ^ (u64)rotr(w, (N + 1 - k) % N)) & mask; m ^= 1ULL << (half - 1);
        int kept = (N - pop128(w ^ rotr(w, k)) - 1) / 2, q = -S[k]; bad |= (u64)(q & 1); q = q / 2 - 1; bad |= (u64)(q & 1); q /= 2;
        int d = kept - q; bad |= (u64)(d & 1); M[k - 1] = m | (u64)(d / 2 & 1) << H;
    }
    if (bad) { *cons = 0; *nul = -1; return 0; }
    for (int r = H; r % 4; r++) M[r] = 0;
    for (int c = 0; c < H; c++) {
        int p = rk; while (p < H && !(M[p] >> c & 1)) p++;
        if (p == H) continue;
        u64 a = M[p]; M[p] = M[rk]; M[rk] = 0;
        const __m256i A = _mm256_set1_epi64x((long long)a), one = _mm256_set1_epi64x(1), z = _mm256_setzero_si256(); const __m128i sh = _mm_cvtsi32_si128(c);
        for (int r = 0; r < H; r += 4) {
            __m256i v = _mm256_load_si256((const __m256i *)(M + r)), b = _mm256_sub_epi64(z, _mm256_and_si256(_mm256_srl_epi64(v, sh), one));
            _mm256_store_si256((__m256i *)(M + r), _mm256_xor_si256(v, _mm256_and_si256(b, A)));
        }
        M[rk] = a; piv[rk++] = c;
    }
    *nul = H - rk; *cons = 1;
    for (int r = rk; r < H; r++) if (M[r]) { *cons = 0; return 0; }
    if (*nul > 20 || 1 << *nul > maxc) die("nullity above the limit of this program");
    u64 pm = 0; for (int r = 0; r < rk; r++) pm |= 1ULL << piv[r];
    int fr[64], nf = 0, nc = 0; for (int c = 0; c < H; c++) if (!(pm >> c & 1)) fr[nf++] = c;
    for (int e = 0; e < 1 << nf; e++) {
        u64 x = 0; for (int i = 0; i < nf; i++) if (e >> i & 1) x |= 1ULL << fr[i];
        u64 y = x; for (int r = 0; r < rk; r++) if ((__builtin_popcountll(M[r] & mask & x) & 1) ^ (int)(M[r] >> H)) y |= 1ULL << piv[r];
        cand[nc++] = ~y & mask;
    }
    return nc;
}
static int exact(const int *S, u64 C, u64 D) {
    int p[64], q[64]; paf(C, p); paf(D, q);
    for (int k = 1; k <= H; k++) if (S[k] + p[k] + q[k]) return 0;
    return 1;
}
/* ---- row sums */
typedef struct { int s[4], p[4]; } Dec4;             /* |sums| a >= b >= c >= d, popcounts of the rows with x_0 = +1 */
static int pc_of(int s) { int x = ((s - N) % 4 + 4) % 4 == 0 ? s : -s; return (x - 1 + 2 * H) / 4; }   /* x = 1 + 2 (2p - H) */
typedef struct { int a, b, pa, pb, n; int pc[8], pd[8], c[8], d[8]; } Grp;
static int groups(Grp *G) {
    int ng = 0;
    for (int a = 1; a * a <= 4 * N; a += 2) for (int b = 1; b <= a; b += 2) for (int c = 1; c <= b; c += 2) for (int d = 1; d <= c; d += 2) {
        if (a * a + b * b + c * c + d * d != 4 * N) continue;
        int g = 0; while (g < ng && (G[g].a != a || G[g].b != b)) g++;
        if (g == ng) { G[g] = (Grp){a, b, pc_of(a), pc_of(b), 0, {0}, {0}, {0}, {0}}; ng++; }
        int m = G[g].n++; G[g].c[m] = c; G[g].d[m] = d; G[g].pc[m] = pc_of(c); G[g].pd[m] = pc_of(d);
        for (int i = 0; i < 4; i++) { int s = (int[]){a, b, c, d}[i], p = pc_of(s); int v = 1 + 2 * (2 * p - H); if (v != s && v != -s) die("popcount"); }
    }
    return ng;
}
static int allowed(const Grp *G, int p, int q) { for (int m = 0; m < G->n; m++) if ((G->pc[m] == p && G->pd[m] == q) || (G->pc[m] == q && G->pd[m] == p)) return 1; return 0; }
/* ---- every code of popcount p whose PSD stays at or under 4n + 1e-6, handed to a callback with its transform */
typedef void (*Row)(void *ctx, int th, u64 code, const double *P);
static double GAPIN, GAPOUT; static u64 INWIN;       /* least |max PSD - 4n| of a kept row, least max PSD - 4n of a rejected one, kept rows over 4n */
static u64 scan(int p, u64 clo, u64 chi, Row f, void *ctx) {   /* codes with clo <= code < chi */
    int hb = H - LB; if (hb < 0) die("n too small for the scan");
    static uint16_t *lst[LB + 1]; static int ln[LB + 1];
    if (!lst[0]) for (int q = 0; q <= LB; q++) { lst[q] = malloc(2 * BIN[LB][q] + 2); ln[q] = 0; for (int v = 0; v < 1 << LB; v++) if (__builtin_popcount(v) == q) lst[q][ln[q]++] = (uint16_t)v; }
    const float lim = (float)(sqrt(4.0 * N) + 1e-3); const double cut = 4.0 * N + 1e-6;
    double gi = 1e9, go = 1e9; u64 seen = 0, win = 0;
#pragma omp parallel for schedule(dynamic, 256) num_threads(TH) reduction(min : gi, go) reduction(+ : seen, win)
    for (long hi = 0; hi < 1L << hb; hi++) {
        int q = p - __builtin_popcountl(hi); if (q < 0 || q > LB) continue;
        u64 h = (u64)hi << LB; if (h + (1 << LB) <= clo || h >= chi) continue;
        double X[VW], P[VW]; float base[VW] __attribute__((aligned(32))); xhat(h, X); for (int k = 0; k < VW; k++) base[k] = k < H ? (float)X[k] : 0.f;
        const __m256 L = _mm256_set1_ps(lim), sg = _mm256_set1_ps(-0.f); __m256 bv[5]; for (int i = 0; i < 5; i++) bv[i] = _mm256_load_ps(base + 8 * i);
        int th = omp_get_thread_num();
        for (int e = 0; e < ln[q]; e++) {
            const float *lf = LF[lst[q][e]]; int i = 0;
            u64 c = h | lst[q][e]; if (c < clo || c >= chi) continue;
            seen++;
            for (; i < 5; i++) if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_andnot_ps(sg, _mm256_add_ps(bv[i], _mm256_load_ps(lf + 8 * i))), L, _CMP_GT_OQ))) break;
            if (i < 5) continue;
            xhat(c, X); double m = maxpsd(X, P);
            if (m > cut) { if (m - 4.0 * N < go) go = m - 4.0 * N; continue; }
            win += m > 4.0 * N; if (fabs(4.0 * N - m) < gi) gi = fabs(4.0 * N - m);
            f(ctx, th, c, P);
        }
    }
    if (gi < GAPIN) GAPIN = gi;
    if (go < GAPOUT) GAPOUT = go;
    INWIN += win;
    return seen;
}
/* ---- the engine's level test: 256 levels of the float PSD against 4n - PSD_A */
static inline int levB(double psd) { int v = (int)((double)(float)psd * 256 / (double)(4 * N + 1)); return v < 0 ? 0 : v > 255 ? 255 : v; }
static inline int levA(double psd) { int v = (int)((4.0 * N - (double)(float)psd) * 256 / (double)(4 * N + 1)); return v < 0 ? 0 : v > 255 ? 255 : v; }
static int cmp64(const void *a, const void *b) { u64 x = *(const u64 *)a, y = *(const u64 *)b; return x < y ? -1 : x > y; }

/* ============================================================ census (small n) */
typedef struct { u64 *v; long n, cap; } Vec;
static void push(Vec *a, u64 x) { if (a->n == a->cap) { a->cap = a->cap ? 2 * a->cap : 1024; a->v = realloc(a->v, 8 * a->cap); if (!a->v) die("memory"); } a->v[a->n++] = x; }
static Vec *TV;
static void rowA(void *ctx, int th, u64 c, const double *P) { (void)ctx; (void)P; if (canonical(c)) push(&TV[th], c); }
static void rowB(void *ctx, int th, u64 c, const double *P) { (void)ctx; (void)P; push(&TV[th], c); }
static Vec gather(void) { Vec r = {0}; for (int t = 0; t < TH; t++) { for (long i = 0; i < TV[t].n; i++) push(&r, TV[t].v[i]); free(TV[t].v); TV[t] = (Vec){0}; } qsort(r.v, r.n, 8, cmp64); return r; }
static void sort4(u64 *q) { for (int a = 0; a < 3; a++) for (int b = 0; b < 3 - a; b++) if (q[b] > q[b + 1]) { u64 t = q[b]; q[b] = q[b + 1]; q[b + 1] = t; } }
static int cmpq(const void *a, const void *b) { return memcmp(a, b, 32); }
static void print_row(FILE *f, u64 c) { for (int j = 0; j < N; j++) { int q = j > H ? N - j : j; fputc(!q || (c >> (q - 1) & 1) ? '+' : '-', f); } }
static void census(void) {
    Grp G[64]; int ng = groups(G); long nsol = 0, cap = 0; u64 (*sol)[4] = NULL; u64 tp = 0, tc = 0;
    TV = calloc(TH, sizeof(Vec));
    for (int g = 0; g < ng; g++) {
        scan(G[g].pa, 0, ~0ULL, rowA, NULL); Vec A = gather(); scan(G[g].pb, 0, ~0ULL, rowB, NULL); Vec B = gather();
        double *PB = malloc(sizeof(double) * (size_t)VW * (B.n + 1)); for (long i = 0; i < B.n; i++) { double X[VW]; xhat(B.v[i], X); for (int k = 0; k < VW; k++) PB[i * VW + k] = k < H ? X[k] * X[k] : 0; }
        u64 pairs = 0, con = 0;
#pragma omp parallel for schedule(dynamic, 16) num_threads(TH) reduction(+ : pairs, con)
        for (long i = 0; i < A.n; i++) {
            double X[VW], cap4[VW]; xhat(A.v[i], X); for (int k = 0; k < VW; k++) cap4[k] = k < H ? 4.0 * N + 1e-6 - X[k] * X[k] : 1e9;
            int pa[64]; paf(A.v[i], pa);
            for (long j = 0; j < B.n; j++) {
                const double *pb = PB + j * VW; int bad = 0;
                for (int k = 0; k < H && !bad; k += 4) bad = _mm256_movemask_pd(_mm256_cmp_pd(_mm256_loadu_pd(pb + k), _mm256_loadu_pd(cap4 + k), _CMP_GT_OQ));
                if (bad) continue;
                pairs++;
                int S[64], q[64], cons, nul; paf(B.v[j], q); for (int k = 1; k <= H; k++) S[k] = pa[k] + q[k];
                u64 cand[4096]; int nc = solve(S, A.v[i] ^ B.v[j], &cons, &nul, cand, 4096); con += (u64)cons;
                for (int c = 0; c < nc; c++) {
                    u64 C = cand[c], D = C ^ (~(A.v[i] ^ B.v[j]) & ((1ULL << H) - 1));
                    if (!allowed(&G[g], __builtin_popcountll(C), __builtin_popcountll(D)) || !exact(S, C, D)) continue;
                    u64 q4[4] = {A.v[i], B.v[j], C, D}, best[4]; sort4(q4); memcpy(best, q4, 32);
                    for (int d = 0; d < ND; d++) { u64 r[4]; for (int u = 0; u < 4; u++) r[u] = dec(q4[u], d); sort4(r); for (int u = 0; u < 4; u++) if (r[u] != best[u]) { if (r[u] < best[u]) memcpy(best, r, 32); break; } }
#pragma omp critical
                    { if (nsol == cap) { cap = cap ? 2 * cap : 64; sol = realloc(sol, 32 * cap); } memcpy(sol[nsol++], best, 32); }
                }
            }
        }
        fprintf(stderr, "n=%d group (%d,%d): %ld canonical A, %ld B, %llu pairs, %llu consistent\n", N, G[g].a, G[g].b, A.n, B.n, (unsigned long long)pairs, (unsigned long long)con);
        tp += pairs; tc += con; free(A.v); free(B.v); free(PB);
    }
    qsort(sol, nsol, 32, cmpq); long nc = 0;
    for (long i = 0; i < nsol; i++) if (!i || memcmp(sol[i], sol[i - 1], 32)) { nc++; for (int u = 0; u < 4; u++) { if (u) putchar(' '); print_row(stdout, sol[i][u]); } putchar('\n'); }
    fprintf(stderr, "n=%d: %d groups, %llu pairs, %llu consistent, %ld solutions met, %ld classes\n", N, ng, (unsigned long long)tp, (unsigned long long)tc, nsol, nc);
}

/* ============================================================ cover */
typedef struct { double key; u64 code; } Inc;        /* a PSD value next to a level boundary: key = 1000 k + m */
typedef struct { Inc *v; long n, cap; } IVec;
static void ipush(IVec *a, double key, u64 c) { if (a->n == a->cap) { a->cap = a->cap ? 2 * a->cap : 1024; a->v = realloc(a->v, sizeof(Inc) * a->cap); } a->v[a->n++] = (Inc){key, c}; }
static int cmpi(const void *a, const void *b) { const Inc *x = a, *y = b; return x->key < y->key ? -1 : x->key > y->key ? 1 : x->code < y->code ? -1 : x->code > y->code; }
typedef struct { int isA, np; u64 thr[65]; int tb; u64 **cls; u64 cnt[256][64]; IVec *inc; double win; } Cov;
static void rowC(void *ctx, int th, u64 c, const double *P) {
    Cov *C = ctx; if (C->isA && !canonical(c)) return;
    int i = 0; while (i + 1 < C->np && c >= C->thr[i + 1]) i++;
    C->cnt[th][i]++; C->cls[th * C->np + i][c >> C->tb]++;
    const double w = 256.0 / (4 * N + 1), iw = (4 * N + 1) / 256.0;
    for (int k = 0; k < H; k++) {
        double y = C->isA ? 4.0 * N - P[k] : P[k], m = floor(y * w + 0.5);
        if (m >= 1 && fabs(y - m * iw) <= C->win) ipush(&C->inc[th], 1000.0 * k + m, c);
    }
}
static void wht(int64_t *a, long n) { for (long h = 1; h < n; h *= 2) for (long i = 0; i < n; i += 2 * h) for (long j = i; j < i + h; j++) { int64_t x = a[j], y = a[j + h]; a[j] = x + y; a[j + h] = x - y; } }
static Cov *cover_rows(int p, int isA, int np, int tb) {
    Cov *C = calloc(1, sizeof(Cov)); C->isA = isA; C->np = np; C->tb = tb; C->win = isA ? 5e-5 : 1e-4;
    for (int i = 0; i <= np; i++) C->thr[i] = i == 0 ? 0 : i == np ? ~0ULL : unrank((u64)((u128)BIN[H][p] * i / np), p);
    C->cls = malloc(sizeof(u64 *) * TH * np); for (int i = 0; i < TH * np; i++) C->cls[i] = calloc(1UL << (H - tb), 8);
    C->inc = calloc(TH, sizeof(IVec));
    u64 seen = scan(p, 0, ~0ULL, rowC, C); if (seen != BIN[H][p]) die("the scan did not see every code");
    for (int t = 1; t < TH; t++) for (int i = 0; i < np; i++) { C->cnt[0][i] += C->cnt[t][i]; for (long c = 0; c < 1L << (H - tb); c++) C->cls[i][c] += C->cls[t * np + i][c]; }
    for (int t = 1; t < TH; t++) for (long i = 0; i < C->inc[t].n; i++) ipush(&C->inc[0], C->inc[t].v[i].key, C->inc[t].v[i].code);
    qsort(C->inc[0].v, C->inc[0].n, sizeof(Inc), cmpi);
    printf("rows %s popcount %d: %llu codes, kept", isA ? "A" : "B", p, (unsigned long long)seen);
    for (int i = 0; i < np; i++) printf(" %llu", (unsigned long long)C->cnt[0][i]);
    printf("; %ld PSD values within %.0e of a level boundary\n", C->inc[0].n, C->win); fflush(stdout);
    return C;
}
static void cover(const char *plan) {
    Grp G[64]; int ng = groups(G); int J[64], Pc[64], Sl[64]; int seen = 0;
    FILE *f = fopen(plan, "r"); if (!f) die("no plan"); char line[1024];
    while (fgets(line, sizeof line, f)) { int g, a, b; char *q; if (sscanf(line, "PLAN group=%d s=(%d,%d)", &g, &a, &b) != 3) continue;
        if (g >= ng || G[g].a != a || G[g].b != b) die("the plan has another group list");
        q = strstr(line, "aparts="); J[g] = atoi(q + 7); q = strstr(line, "bpieces="); Pc[g] = atoi(q + 8); q = strstr(line, " slices="); Sl[g] = atoi(q + 8); if (J[g] != 1) die("one A part expected"); seen++; }
    fclose(f); if (seen != ng) die("the plan does not list every group");
    int tb = H < 18 ? H : 18; if (H - tb > 20) tb = H - 20;
    long ncl = 1L << (H - tb); GAPIN = GAPOUT = 1e9;
    printf("n=%d: %d groups of row sums", N, ng); for (int g = 0; g < ng; g++) for (int m = 0; m < G[g].n; m++) printf(" (%d,%d,%d,%d)", G[g].a, G[g].b, G[g].c[m], G[g].d[m]); printf("\n");
    Cov *CA[64] = {0}, *CB[64] = {0}; u64 tested = 0, near = 0, cons = 0, found = 0, lost = 0;
    for (int g = 0; g < ng; g++) {
        for (int e = 0; e < g; e++) { if (G[e].pa == G[g].pa) CA[g] = CA[e]; if (G[e].pb == G[g].pb && Pc[e] == Pc[g]) CB[g] = CB[e]; }
        if (!CA[g]) CA[g] = cover_rows(G[g].pa, 1, 1, tb);
        if (!CB[g]) CB[g] = cover_rows(G[g].pb, 0, Pc[g], tb);
        printf("group %d (%d,%d): A %llu, B", g, G[g].a, G[g].b, (unsigned long long)CA[g]->cnt[0][0]); for (int i = 0; i < Pc[g]; i++) printf(" %llu", (unsigned long long)CB[g]->cnt[0][i]); printf("\n");
        int64_t *wa = malloc(8 * ncl), *wb = malloc(8 * ncl), *wn = malloc(8 * ncl); double rowpairs = 0;
        for (long c = 0; c < ncl; c++) wa[c] = (int64_t)CA[g]->cls[0][c];
        wht(wa, ncl);
        for (int i = 0; i < Pc[g]; i++) {
            for (long c = 0; c < ncl; c++) { wb[c] = CB[g]->cls[i][c] > 0; wn[c] = (int64_t)CB[g]->cls[i][c]; }
            wht(wb, ncl); wht(wn, ncl); for (long c = 0; c < ncl; c++) { wb[c] *= wa[c]; } wht(wb, ncl);
            for (int l = 0; l < Sl[g]; l++) {
                long lo = (long)((__int128)ncl * l / Sl[g]), hi = (long)((__int128)ncl * (l + 1) / Sl[g]); int64_t v = 0;
                for (long c = lo; c < hi; c++) v += wb[c] / ncl;
                printf("unit g%d-a0.1-b%d.%d-s%d.%d visits %lld\n", g, i, Pc[g], l, Sl[g], (long long)v);
            }
            rowpairs += (double)CB[g]->cnt[0][i] * (double)CA[g]->cnt[0][0];
        }
        free(wa); free(wb); free(wn);
        /* pairs the level test could drop although PSD_A + PSD_B <= 4n: both values sit next to one level boundary */
        const Inc *a = CA[g]->inc[0].v, *b = CB[g]->inc[0].v; long na = CA[g]->inc[0].n, nb = CB[g]->inc[0].n, i = 0, j = 0; u64 t0 = 0, n0 = 0, c0 = 0, f0 = 0, l0 = 0;
        while (i < na && j < nb) {
            if (a[i].key < b[j].key) { i++; continue; }
            if (a[i].key > b[j].key) { j++; continue; }
            long ie = i, je = j; while (ie < na && a[ie].key == a[i].key) ie++; while (je < nb && b[je].key == b[j].key) je++;
#pragma omp parallel for schedule(dynamic, 1) num_threads(TH) reduction(+ : t0, n0, c0, f0, l0)
            for (long x = i; x < ie; x++) {
                double XA[VW], XB[VW]; xhat(a[x].code, XA); int pa[64], pb[64], S[64]; paf(a[x].code, pa);
                for (long y = j; y < je; y++) {
                    t0++; xhat(b[y].code, XB); int ok = 1, dropped = 0;
                    for (int k = 0; k < H && ok; k++) { double sa = XA[k] * XA[k], sb = XB[k] * XB[k]; if (sa + sb > 4.0 * N + 1e-9) ok = 0; if (levB(sb) > levA(sa)) dropped = 1; }
                    if (!ok) continue;
                    n0++; l0 += (u64)dropped; paf(b[y].code, pb); for (int k = 1; k <= H; k++) S[k] = pa[k] + pb[k];
                    int cn, nu; u64 cand[4096]; u64 t = a[x].code ^ b[y].code; int nc = solve(S, t, &cn, &nu, cand, 4096); c0 += (u64)cn;
                    for (int c = 0; c < nc; c++) if (exact(S, cand[c], cand[c] ^ (~t & ((1ULL << H) - 1)))) f0++;
                }
            }
            i = ie; j = je;
        }
        printf("group %d: %.6g row pairs; %llu boundary pairs tested, %llu of them under the ceiling at every frequency, %llu of those dropped by the level test, %llu consistent, %llu solutions\n", g, rowpairs, (unsigned long long)t0, (unsigned long long)n0, (unsigned long long)l0, (unsigned long long)c0, (unsigned long long)f0);
        fflush(stdout); tested += t0; near += n0; cons += c0; found += f0; lost += l0;
    }
    printf("all groups: %llu boundary pairs tested, %llu under the ceiling, %llu dropped by the level test, %llu consistent, %llu solutions\n", (unsigned long long)tested, (unsigned long long)near, (unsigned long long)lost, (unsigned long long)cons, (unsigned long long)found);
    printf("least |max PSD - 4n| of a kept row %.3e; least max PSD - 4n of a rejected row %.3e; kept rows with 4n < max PSD <= 4n + 1e-6: %llu\n", GAPIN, GAPOUT, (unsigned long long)INWIN);
}

/* The pattern t = all ones, c = d, belongs to the pairs with b_j = -a_j at every j != 0: count them by B piece. */
typedef struct { int pb, np; long long pass[256][64], cons[256][64], lift[256][64]; } Comp;
static void rowN(void *ctx, int th, u64 c, const double *P) {
    Comp *Q = ctx; if (!canonical(c)) return;
    u64 b = ~c & ((1ULL << H) - 1); double X[VW], R[VW]; xhat(b, X); if (maxpsd(X, R) > 4.0 * N + 1e-6) return;
    for (int k = 0; k < H; k++) if (levB(R[k]) > levA(P[k])) return;
    u64 r = rank_of(b), nb = BIN[H][Q->pb]; int i = 0; while (i + 1 < Q->np && r >= (u64)((u128)nb * (i + 1) / Q->np)) i++;
    int p[64], q[64], S[64], cn, nu; paf(c, p); paf(b, q); for (int k = 1; k <= H; k++) S[k] = p[k] + q[k];
    u64 cand[4096]; int nc = solve(S, c ^ b, &cn, &nu, cand, 4096); Q->pass[th][i]++; Q->cons[th][i] += cn; Q->lift[th][i] += nc;
}
static void complement(int np) {
    Grp G[64]; int ng = groups(G);
    for (int g = 0; g < ng; g++) {
        if (G[g].pa + G[g].pb != H) { printf("group %d (%d,%d): no pair has b = -a off zero (popcounts %d + %d, not %d)\n", g, G[g].a, G[g].b, G[g].pa, G[g].pb, H); continue; }
        Comp *Q = calloc(1, sizeof(Comp)); Q->pb = G[g].pb; Q->np = np; scan(G[g].pa, 0, ~0ULL, rowN, Q);
        for (int t = 1; t < TH; t++) for (int i = 0; i < np; i++) { Q->pass[0][i] += Q->pass[t][i]; Q->cons[0][i] += Q->cons[t][i]; Q->lift[0][i] += Q->lift[t][i]; }
        for (int i = 0; i < np; i++) printf("group %d (%d,%d) piece %d/%d: %lld pairs with b = -a off zero pass the filter, %lld consistent, %lld solutions of their systems\n", g, G[g].a, G[g].b, i, np, Q->pass[0][i], Q->cons[0][i], Q->lift[0][i]);
        free(Q);
    }
}

/* ============================================================ one unit */
typedef struct { u64 code; uint8_t lv[VW]; int8_t paf[VW]; } Rec;
typedef struct { Rec *v; long n, cap; } RVec;
static RVec *RV; static int UA, UJ, UJj;
static void rowU(void *ctx, int th, u64 c, const double *P) {
    (void)ctx; if (UA) { if ((int)(rank_of(c) / 4096 % (u64)UJ) != UJj || !canonical(c)) return; }
    RVec *r = &RV[th]; if (r->n == r->cap) { r->cap = r->cap ? 2 * r->cap : 1024; r->v = realloc(r->v, sizeof(Rec) * r->cap); if (!r->v) die("memory"); }
    Rec *e = &r->v[r->n++]; e->code = c; int q[64]; paf(c, q);
    for (int k = 0; k < VW; k++) { e->lv[k] = k < H ? (uint8_t)(UA ? levA(P[k]) : levB(P[k])) : UA ? 255 : 0; e->paf[k] = k < H ? (int8_t)q[k + 1] : 0; }
}
static int cmpr(const void *a, const void *b) { u64 x = ((const Rec *)a)->code, y = ((const Rec *)b)->code; return x < y ? -1 : x > y; }
static RVec urows(int p, int isA, u64 clo, u64 chi) {
    UA = isA; RV = calloc(TH, sizeof(RVec)); scan(p, clo, chi, rowU, NULL); long n = 0; for (int t = 0; t < TH; t++) n += RV[t].n;
    RVec r = {malloc(sizeof(Rec) * (n + 1)), 0, n}; for (int t = 0; t < TH; t++) { memcpy(r.v + r.n, RV[t].v, sizeof(Rec) * RV[t].n); r.n += RV[t].n; free(RV[t].v); }
    free(RV); qsort(r.v, r.n, sizeof(Rec), cmpr); return r;
}
static inline int under(const Rec *a, const Rec *b) {
    __m256i x = _mm256_loadu_si256((const __m256i *)a->lv), y = _mm256_loadu_si256((const __m256i *)b->lv);
    if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(x, y), x)) != -1) return 0;
    for (int k = 32; k < H; k++) if (b->lv[k] > a->lv[k]) return 0;
    return 1;
}
static u64 rnd(u64 *s) { u64 z = *s += 0x9E3779B97F4A7C15ULL; z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9ULL; z = (z ^ z >> 27) * 0x94D049BB133111EBULL; return z ^ z >> 31; }
static u64 rcode(u64 *s, int p) { u64 c = 0; while (__builtin_popcountll(c) < p) c |= 1ULL << rnd(s) % (u64)H; return c; }
static void one_unit(int g, int J, int j, int P, int i, int S, int l, int plants, const char *out) {
    Grp G[64]; int ng = groups(G); if (g >= ng) die("group"); int tb = H < 18 ? H : 18; if (H - tb > 20) tb = H - 20; long ncl = 1L << (H - tb);
    UJ = J; UJj = j; u64 nb = BIN[H][G[g].pb], r0 = (u64)((u128)nb * i / P), r1 = (u64)((u128)nb * (i + 1) / P);
    RVec A = urows(G[g].pa, 1, 0, ~0ULL), B = urows(G[g].pb, 0, r0 ? unrank(r0, G[g].pb) : 0, r1 == nb ? ~0ULL : unrank(r1, G[g].pb));
    long *bs = calloc(ncl + 1, 8), lo = (long)((__int128)ncl * l / S), hi = (long)((__int128)ncl * (l + 1) / S);
    for (long x = 0; x < B.n; x++) bs[(B.v[x].code >> tb) + 1]++;
    for (long c = 0; c < ncl; c++) bs[c + 1] += bs[c];
    int nz = 0; long *cl = malloc(8 * ncl); for (long c = 0; c < ncl; c++) if (bs[c + 1] > bs[c]) cl[nz++] = c;
    u64 pairs = 0, pass = 0, lifts = 0, rs = 0, quads = 0, visits = 0, maxnul = 0; int eq = G[g].a == G[g].b;
#pragma omp parallel for schedule(dynamic, 64) num_threads(TH) reduction(+ : pairs, pass, lifts, rs, quads, visits) reduction(max : maxnul)
    for (long x = 0; x < A.n; x++) {
        const Rec *a = &A.v[x]; long ca = (long)(a->code >> tb);
        for (int z = 0; z < nz; z++) {
            long c = cl[z], phi = ca ^ c; if (phi < lo || phi >= hi) continue;
            visits++;
            for (long y = bs[c]; y < bs[c + 1]; y++) {
                const Rec *b = &B.v[y]; if (!under(a, b) || (eq && b->code < a->code)) continue;
                pairs++; int s[64], cn, nu; for (int k = 0; k < H; k++) s[k + 1] = a->paf[k] + b->paf[k];
                u64 t = a->code ^ b->code, cand[4096], nt = ~t & ((1ULL << H) - 1); int nc = solve_fast(s, t, &cn, &nu, cand, 4096); pass += (u64)cn; lifts += (u64)nc;
                if (!(pairs & 1023)) { u64 c2[4096]; int cn2, nu2, n2 = solve(s, t, &cn2, &nu2, c2, 4096); if (n2 != nc || cn2 != cn || (cn && nu2 != nu)) die("the two solvers differ"); qsort(c2, n2, 8, cmp64); qsort(cand, nc, 8, cmp64); if (memcmp(c2, cand, 8 * (size_t)nc)) die("the two solvers differ"); } if ((u64)nu > maxnul && nu >= 0) maxnul = (u64)nu;
                for (int e = 0; e < nc; e++) { u64 C = cand[e], D = C ^ nt; int pc = __builtin_popcountll(C), pd = __builtin_popcountll(D); if (!allowed(&G[g], pc, pd) || (pc == pd && C > D)) continue; rs++; quads += (u64)exact(s, C, D); }
            }
        }
    }
    printf("unit g=%d A part %d/%d B piece %d/%d slices %d/%d: A %ld B %ld pairs %llu consistent %llu lifts %llu row-sum %llu quadruples %llu visits %llu max nullity %llu\n", g, j, J, i, P, l, S, A.n, B.n, (unsigned long long)pairs,
           (unsigned long long)pass, (unsigned long long)lifts, (unsigned long long)rs, (unsigned long long)quads, (unsigned long long)visits, (unsigned long long)maxnul);
    if (!plants) return;
    FILE *f = fopen(out, "w"); if (!f) die("cannot write the plants"); u64 sd = 0x71ULL * 1000003 + (u64)(g * 100 + i); int np = 0; char *used = calloc(A.n + 1, 1);
    while (np < plants) {
        long x = (long)(rnd(&sd) % (u64)A.n), y = (long)(rnd(&sd) % (u64)B.n); if (used[x] || !under(&A.v[x], &B.v[y])) continue;
        int m = (int)(rnd(&sd) % (u64)G[g].n); u64 C, D; long phi;
        do { C = rcode(&sd, G[g].pc[m]); D = rcode(&sd, G[g].pd[m]); phi = (long)((~(C ^ D) & ((1ULL << H) - 1)) >> tb); } while (phi < lo || phi >= hi);
        int pc[64], pd[64], fit = 1; paf(C, pc); paf(D, pd);
        for (int k = 1; k <= H; k++) { int v = -(B.v[y].paf[k - 1] + pc[k] + pd[k]); if (v < -127 || v > 127) fit = 0; }
        if (!fit) continue;
        used[x] = 1; np++; fprintf(f, "%llu %llu %llu %llu\n", (unsigned long long)A.v[x].code, (unsigned long long)B.v[y].code, (unsigned long long)C, (unsigned long long)D);
    }
    fclose(f); printf("%d plants written to %s\n", np, out);
}
/* ============================================================ pairs of a group from a sample of its rows */
static void estimate(int g, long want, double cntA, double cntB, u64 seed) {
    Grp G[64]; int ng = groups(G); if (g >= ng) die("group"); RVec R[2];
    for (int side = 0; side < 2; side++) {               /* side 0: canonical A rows under the ceiling, side 1: B rows */
        int p = side ? G[g].pb : G[g].pa; u64 nc = BIN[H][p]; RV = calloc(TH, sizeof(RVec)); UA = !side; UJ = 1; UJj = 0; long have = 0;
#pragma omp parallel num_threads(TH)
        { u64 sd = seed * 1000 + (u64)(100 * g + 50 * side + omp_get_thread_num()); int th = omp_get_thread_num();
            for (;;) { long h;
#pragma omp atomic read
                h = have;
                if (h >= want) break;
                u64 c = unrank(rnd(&sd) % nc, p); double X[VW], P[VW]; if (!side && !canonical(c)) continue; xhat(c, X); if (maxpsd(X, P) > 4.0 * N + 1e-6) continue;
                rowU(NULL, th, c, P);
#pragma omp atomic
                have++; } }
        long n = 0; for (int t = 0; t < TH; t++) n += RV[t].n;
        R[side] = (RVec){malloc(sizeof(Rec) * (n + 1)), 0, n}; for (int t = 0; t < TH; t++) { memcpy(R[side].v + R[side].n, RV[t].v, sizeof(Rec) * RV[t].n); R[side].n += RV[t].n; free(RV[t].v); } free(RV);
    }
    long nA = R[0].n, nB = R[1].n; int *ha = calloc(nA, sizeof(int)), *hb = calloc((size_t)TH * nB, sizeof(int));
#pragma omp parallel for schedule(dynamic, 64) num_threads(TH)
    for (long x = 0; x < nA; x++) { int *h = hb + (size_t)omp_get_thread_num() * nB; for (long y = 0; y < nB; y++) if (under(&R[0].v[x], &R[1].v[y])) { ha[x]++; h[y]++; } }
    double m = 0, va = 0, vb = 0; for (long x = 0; x < nA; x++) m += ha[x];
    m /= (double)nA * nB; for (long x = 0; x < nA; x++) { double e = (double)ha[x] / nB - m; va += e * e; }
    for (long y = 0; y < nB; y++) { long h = 0; for (int t = 0; t < TH; t++) h += hb[(size_t)t * nB + y]; double e = (double)h / nA - m; vb += e * e; }
    va /= nA - 1; vb /= nB - 1; double se = sqrt(va / nA + vb / nB);
    printf("group %d (%d,%d): %ld A and %ld B rows drawn, pair fraction %.6e, relative standard deviation by row %.3f (A) and %.3f (B); %.6e pairs, relative standard error %.4f; with 2000 rows of each it would be %.4f\n", g, G[g].a, G[g].b, nA, nB, m,
           sqrt(va) / m, sqrt(vb) / m, m * cntA * cntB, se / m, sqrt((va + vb) / 2000) / m);
}
int main(int argc, char **argv) {
    if (argc < 4) die("usage: see the header");
    init(atoi(argv[2])); TH = atoi(argv[3]); if (TH > 256 || TH < 1) die("threads"); dec_init(); rep_init(); GAPIN = GAPOUT = 1e9;
    if (!strcmp(argv[1], "census")) census();
    else if (!strcmp(argv[1], "cover") && argc > 4) cover(argv[4]);
    else if (!strcmp(argv[1], "estimate") && argc > 7) estimate(atoi(argv[4]), atol(argv[5]), atof(argv[6]), atof(argv[7]), 71);
    else if (!strcmp(argv[1], "complement") && argc > 4) complement(atoi(argv[4]));
    else if (!strcmp(argv[1], "unit") && argc > 10) one_unit(atoi(argv[4]), atoi(argv[5]), atoi(argv[6]), atoi(argv[7]), atoi(argv[8]), atoi(argv[9]), atoi(argv[10]), argc > 12 ? atoi(argv[11]) : 0, argc > 12 ? argv[12] : NULL);
    else die("usage: see the header");
    return 0;
}
