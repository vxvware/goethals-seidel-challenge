# usage: replan_gen.py OUT DELTA a|ap ROWS (e.g. 3,11,15). Plan A = a or a' with the given row sums so that, for each block, the window centres sum to the block's exact
# autocorrelation sum (r*r - 89)/2 over lags 1..44 (within DELTA), keeping the model yield as high as possible.
# Warning: its windows are not constant on the orbits of the multiplier group H, which the join (tj7f) needs. Widen them with
# union_plan.py before a join; round 6 (2026-12-29) lost its first join to this.
import itertools, math, sys
n, m, base, sig = 89, 44, 1, math.sqrt(89)
C = [sorted(pow(3, 8 * k + i, n) for k in range(11)) for i in range(8)]
def seq(neg):
    S = set().union(*(C[i] for i in neg)); return [-1 if j in S else 1 for j in range(n)]
def paf(a): return [sum(a[j] * a[(j + s) % n] for j in range(n)) for s in range(1, m + 1)]
DELTA = int(sys.argv[2])
A = seq((2, 4, 5, 7)) if sys.argv[3] == 'a' else seq((4, 5, 6, 7))
rows = tuple(int(x) for x in sys.argv[4].split(','))
exact = [(r * r - n) // 2 for r in rows]
mu = [(r * r - n) / (n - 1) for r in rows]
pm = lambda i, v: math.exp(-((v - mu[i]) ** 2) / (2 * sig * sig))
Z = [sum(pm(i, base + 4 * k) for k in range(-40, 41)) for i in range(3)]
p = paf(A)
cands = {}
for t in sorted({-v for v in p}):
    L = []
    for o in itertools.product(range(-7, 5), repeat=3):
        ws = [[base + 4 * (o[i] + k) for k in range(3)] for i in range(3)]
        J = sum(pm(0, vb) / Z[0] * pm(1, vc) / Z[1] * pm(2, t - vb - vc) / Z[2]
                for vb in ws[0] for vc in ws[1] if (t - vb - vc) in ws[2])
        if J > 0:
            L.append((math.log2(J), tuple(w[1] for w in ws), ws))
    L.sort(reverse=True); cands[t] = L[:60]
choice = [0] * m                                    # index into cands[-p[s]] per lag
def sums():
    return [sum(cands[-p[s]][choice[s]][1][i] for s in range(m)) for i in range(3)]
def viol(sm): return sum(abs(sm[i] - exact[i]) for i in range(3))
sm = sums()
while max(abs(sm[i] - exact[i]) for i in range(3)) > DELTA:
    best = None
    for s in range(m):
        L = cands[-p[s]]; cur = L[choice[s]]
        for k, c in enumerate(L):
            new = [sm[i] - cur[1][i] + c[1][i] for i in range(3)]
            dv = viol(sm) - viol(new)
            if dv <= 0: continue
            cost = (cur[0] - c[0]) / dv
            if best is None or cost < best[0]: best = (cost, s, k, new)
    _, s, k, sm = best; choice[s] = k
E = sum(cands[-p[s]][choice[s]][0] for s in range(m))
res = [cands[-p[s]][choice[s]][2] for s in range(m)]
for s in range(m):
    assert any(vb + vc + vd == -p[s] for vb in res[s][0] for vc in res[s][1] for vd in res[s][2])
L = [str(n), "".join("+" if v > 0 else "-" for v in A)]
for i in range(3):
    L.append(str(rows[i])); L.append(" ".join("%d %d" % (res[s][i][0], res[s][i][-1]) for s in range(m)))
L.append("11 1 64 2 39 4 78 8 67 16 45 32")
open(sys.argv[1], "w").write("\n".join(L) + "\n")
print("centre sums", sm, "exact", exact, "| model log2 E %.1f" % E)
