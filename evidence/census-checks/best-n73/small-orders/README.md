# Small-order control of the order-73 best engine

Full censuses with research/starter/best/best_hkt2.c (engine best-census-hkt-v2, the source of the order-73 run) at every order r² + r + 1 from 3 to 57, rerun on 2026-12-15:

- `default-n<n>.txt`, `.log`: `gcc -O3 -march=native -fopenmp best_hkt2.c -lm`, run as `./best_hkt2 <n> <threads> default-n<n>.txt`, at n = 3, 7, 13, 21, 31, 43 and 57.
- `wide-n<n>.txt`, `.log`: the `-DWIDE` build of the order-73 run, at n = 3, 7, 13, 21, 31, 43 and 57. Up to 43 they ran on the host recorded as `laptop` in evidence/census-units/best-n73/units.json, with its census binary (sha256 917d3d44…), and their outputs equal the default build's line for line. The run at 57 used 12 threads on K11 with that host's census binary (sha256 21720446…, rebuilt from the pinned source with gcc 16.2.1 and byte-identical) and took 103 s; its output holds the same 9 quadruples as the default build's in another order.

`python3 research/starter/best/checks/mutate/classes.py <files>` checks every row against the defining equations and counts classes under equiv-v1. Every row is a best quadruple, no run caps a system, and the class counts are 1, 2, 2, 7, 2, 5 and 3, the published counts for r = 1 to 7.
