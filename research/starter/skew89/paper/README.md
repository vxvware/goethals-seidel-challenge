# Checks of the 44 skew-Hadamard matrices of order 356

These files build and check the 44 skew-Hadamard matrices of order 356 in V. Russo and T. Vincent, "Skew Hadamard matrices of order 356" (2026). The programs that found the quadruples are in the folder above.

| file | contents |
| --- | --- |
| quadruples356.txt | the eleven quadruples (a, b, c, d) of length 89 |
| check356.py | builds the 44 matrices from the quadruples and checks that each is a skew-Hadamard matrix of order 356, checks skew356.txt and the doubled matrix of order 712, and writes any of the 44 in the format profile4.c reads; integer arithmetic, Python 3.6 or later, no other packages |
| skew356.txt | G_1, the Goethals-Seidel array of quadruple 1 |
| profile4.c | the 4-profile of a Hadamard matrix of order at most 384 |
| profiles356.txt | the 4-profiles of the 44 matrices |

To repeat the checks for G_1:

```
python3 check356.py
cc -O3 -march=native -fopenmp -o profile4 profile4.c
python3 check356.py --write g1.txt 1
./profile4 g1.txt
```

The numbers of sets of four rows with p = 76 differ between the 44 matrices, so the matrices are pairwise inequivalent.
