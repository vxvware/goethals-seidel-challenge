/* piece_cover.c -- A rows under the spectrum ceiling, by class label, for one
 * A piece of the best_hkt2.c census (half-codes [P i / p, P (i+1) / p) with
 * P = 2^(H-1), code y = 2 x half-code, so x_1 = +1).  Uses the definitions of
 * best_cover.c (included with its main renamed) and shares no code with
 * best_hkt2.c.
 *
 *   build: gcc -O3 -march=native -fopenmp piece_cover.c -lm -o piece_cover
 *          (from this directory; best_cover.c is two levels up)
 *   run:   ./piece_cover <n> <q> <threads> <pieces> <piece>
 *   out:   "piece rows R" and one "plabel l count" line per label.
 */
#define main best_cover_main
#include "../../best_cover.c"
#undef main

int main(int argc, char **argv) {
    if (argc < 6) { fprintf(stderr, "usage: piece_cover <n> <q> <threads> <pieces> <piece>\n"); return 2; }
    n = atoi(argv[1]); Q = atoi(argv[2]);
#ifdef _OPENMP
    omp_set_num_threads(atoi(argv[3]));
#endif
    long long pieces = atoll(argv[4]), pc = atoll(argv[5]);
    H = (n - 1) / 2; MASK = ((word)1 << H) - 1;
    gf2_init();
    long long nhalf = 1LL << (H - 1), lo = nhalf * pc / pieces, hi = nhalf * (pc + 1) / pieces;
    double sn[HMAX + 1][HMAX], base[HMAX];
    for (int k = 1; k <= H; k++) {
        base[k - 1] = 0;
        for (int u = 1; u <= H; u++) { sn[u][k - 1] = sin(2.0 * M_PI * u * k / n); base[k - 1] += sn[u][k - 1]; }
    }
    int labbit[HMAX];
    for (int u = 0; u < H; u++) labbit[u] = label(M1col[u]);
    int lab0 = label(U0ZERO);
    const double lim = (4.0 * n - 2.0 + 1e-6 - 1.0) / 4.0;   /* 1 + 4 s^2 <= 4n - 2 (+1e-6) */
    long long *lab = calloc((size_t)1 << Q, sizeof(long long)), rows = 0;
#pragma omp parallel
    {
        long long *ll = calloc((size_t)1 << Q, sizeof(long long)), lr = 0;
#pragma omp for schedule(dynamic, 4096)
        for (long long i = lo; i < hi; i++) {
            word y = (word)i << 1;
            int ok = 1;
            for (int k = 0; k < H && ok; k++) {
                double s = base[k];
                for (int u = 1; u <= H; u++) if ((y >> (u - 1)) & 1) s -= 2.0 * sn[u][k];
                if (s * s > lim) ok = 0;
            }
            if (!ok) continue;
            int lb = lab0;
            for (int u = 0; u < H; u++) if ((y >> u) & 1) lb ^= labbit[u];
            ll[lb]++; lr++;
        }
#pragma omp critical
        { rows += lr; for (int l = 0; l < (1 << Q); l++) lab[l] += ll[l]; }
        free(ll);
    }
    printf("piece %lld of %lld half-codes [%lld, %lld) rows %lld\n", pc, pieces, lo, hi, rows);
    for (int l = 0; l < (1 << Q); l++) printf("plabel %d %lld\n", l, lab[l]);
    /* spot check of the label against direct PAFs */
    for (int it = 0; it < 200; it++) {
        word y = (((word)rnd() % (word)(hi - lo)) + (word)lo) << 1, r = u0_skew(y);
        int lb = lab0; for (int u = 0; u < H; u++) if ((y >> u) & 1) lb ^= labbit[u];
        if (lb != label(r)) { fprintf(stderr, "label mismatch\n"); return 1; }
    }
    return 0;
}
