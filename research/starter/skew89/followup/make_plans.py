# Write pool-join plans for the open questions of the order 356 paper, in the format of
# research/starter/skew89/b001.txt: n; A as +/-; for each of B, C, D its row sum, then "lo hi" for lags 1..44;
# last line |H| and the elements of H. Windows: three consecutive admissible values per lag and block (as in b001.txt),
# chosen by the Gaussian model of research/starter/skew/pool_plan.py for the given A.
import itertools, math, sys
n, m, base, sig = 89, 44, 1, math.sqrt(89)
C = [sorted(pow(3, 8 * k + i, n) for k in range(11)) for i in range(8)]
H = sorted({pow(2, k, n) for k in range(11)})
assert C[0] == H and len(H) == 11

def seq(neg):
    S = set().union(*(C[i] for i in neg))
    return [-1 if j in S else 1 for j in range(n)]

def paf(a):
    return [sum(a[j] * a[(j + s) % n] for j in range(n)) for s in range(1, m + 1)]

def best_windows(A, rows, w=3):
    mu = [(r * r - n) / (n - 1) for r in rows]
    pm = lambda i, v: math.exp(-((v - mu[i]) ** 2) / (2 * sig * sig))
    Z = [sum(pm(i, base + 4 * k) for k in range(-40, 41)) for i in range(3)]
    cache = {}
    def opt(t):
        if t not in cache:
            best = None
            for o in itertools.product(range(-7, 5), repeat=3):
                ws = [[base + 4 * (o[i] + k) for k in range(w)] for i in range(3)]
                J = sum(pm(0, vb) / Z[0] * pm(1, vc) / Z[1] * pm(2, t - vb - vc) / Z[2]
                        for vb in ws[0] for vc in ws[1] if (t - vb - vc) in ws[2])
                if best is None or J > best[0]:
                    best = (J, ws)
            cache[t] = best
        return cache[t]
    return [opt(-v) for v in paf(A)]

def write(path, A, rows):
    res = best_windows(A, rows)
    assert all(J > 0 for J, _ in res)
    p = paf(A)
    for s, (J, ws) in enumerate(res):   # some in-window triple cancels PAF_A at every lag
        assert any(vb + vc + vd == -p[s] for vb in ws[0] for vc in ws[1] for vd in ws[2])
    L = [str(n), "".join("+" if v > 0 else "-" for v in A)]
    for i in range(3):
        L.append(str(rows[i]))
        L.append(" ".join("%d %d" % (res[s][1][i][0], res[s][1][i][-1]) for s in range(m)))
    L.append("11 1 64 2 39 4 78 8 67 16 45 32")       # H = <2> mod 89, written as in b001.txt
    open(path, "w").write("\n".join(L) + "\n")

a, ap = seq((2, 4, 5, 7)), seq((4, 5, 6, 7))
for A in (a, ap):
    assert A[0] == 1 and all(A[j] == -A[n - j] for j in range(1, n))          # skew type, row sum 1
    assert all(A[j] == A[2 * j % n] for j in range(n))                          # invariant under H
    assert sum(A) == 1
write(sys.argv[1] + "/r4_ap.txt", ap, (7, 9, 15))
write(sys.argv[1] + "/r4_a.txt", a, (7, 9, 15))
