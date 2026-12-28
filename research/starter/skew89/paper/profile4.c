/* 4-profile of a Hadamard matrix of order at most 384.
 *
 * usage: profile4 matrix.txt      (one row per line, '+' for 1 and '-' for -1)
 * build: cc -O3 -march=native -fopenmp -o profile4 profile4.c
 *
 * For every set of four rows {i, j, k, l} the program computes
 * |sum over columns c of h_ic h_jc h_kc h_lc| and prints how many sets give
 * each value. Negating or permuting rows or columns does not change these
 * counts, so two Hadamard matrices with different counts are inequivalent.
 * Rows are kept as bit masks of their -1 entries; the sum for four rows is
 * n - 2 * popcount(r_i ^ r_j ^ r_k ^ r_l). */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define NMAX 384
#define W (NMAX / 64)

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    FILE *f = fopen(argv[1], "r");
    if (!f) return 2;
    static uint64_t r[NMAX][W];
    static char line[NMAX + 8];
    int n = 0, len = -1;
    while (fgets(line, sizeof line, f)) {
        int l = (int)strcspn(line, "\r\n");
        if (l == 0) continue;
        if (len < 0) len = l;
        if (l != len || n >= NMAX || len > NMAX) { fprintf(stderr, "bad input\n"); return 2; }
        for (int c = 0; c < l; c++) {
            if (line[c] == '-') r[n][c / 64] |= 1ULL << (c % 64);
            else if (line[c] != '+') { fprintf(stderr, "bad entry\n"); return 2; }
        }
        n++;
    }
    if (n != len) { fprintf(stderr, "matrix is not square\n"); return 2; }
    static long long hist[NMAX + 1];
    #pragma omp parallel
    {
        long long h[NMAX + 1] = {0};
        #pragma omp for schedule(dynamic)
        for (int i = 0; i < n; i++)
            for (int j = i + 1; j < n; j++) {
                uint64_t x[W];
                for (int w = 0; w < W; w++) x[w] = r[i][w] ^ r[j][w];
                for (int k = j + 1; k < n; k++) {
                    uint64_t y[W];
                    for (int w = 0; w < W; w++) y[w] = x[w] ^ r[k][w];
                    for (int l = k + 1; l < n; l++) {
                        int p = 0;
                        for (int w = 0; w < W; w++) p += __builtin_popcountll(y[w] ^ r[l][w]);
                        int s = n - 2 * p;
                        h[s < 0 ? -s : s]++;
                    }
                }
            }
        #pragma omp critical
        for (int v = 0; v <= n; v++) hist[v] += h[v];
    }
    for (int v = 0; v <= n; v++)
        if (hist[v]) printf("%d %lld\n", v, hist[v]);
    return 0;
}
