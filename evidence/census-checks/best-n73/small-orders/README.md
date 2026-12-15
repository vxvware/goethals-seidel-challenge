# Small-order control of the order-73 best engine

Full censuses with research/starter/best/best_hkt2.c (engine best-census-hkt-v2, the source of the order-73 run) at every order r² + r + 1 from 3 to 57, rerun on 2026-12-15:

- `default-n<n>.txt`, `.log`: `gcc -O3 -march=native -fopenmp best_hkt2.c -lm`, run as `./best_hkt2 <n> <threads> default-n<n>.txt`, at n = 3, 7, 13, 21, 31, 43 and 57.
- `wide-n<n>.txt`, `.log`: the `-DWIDE` build of the order-73 run, at n = 3 to 43. Each output equals the default build's after sorting.

`python3 research/starter/best/checks/mutate/classes.py <files>` checks every row against the defining equations and counts classes under equiv-v1. Every row is a best quadruple, no run caps a system, and the class counts are 1, 2, 2, 7, 2, 5 and 3, the published counts for r = 1 to 7.
