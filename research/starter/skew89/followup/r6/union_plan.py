# union_plan.py PLAN OUT: widen each block's window at every lag to the union of its windows over the lag's orbit under the
# multiplier group H listed at the end of the plan. The join (tj7f) expands each row over H and needs windows that are
# constant on these orbits; rows that fit the original windows fit the widened ones, and so do all their images.
import sys
L = open(sys.argv[1]).read().split(); n = int(L[0]); a = L[1]; m = (n - 1) // 2; p = 2; blocks = []
for b in range(3):
    row = int(L[p]); p += 1
    w = {s: [int(L[p + 2 * (s - 1)]), int(L[p + 2 * (s - 1) + 1])] for s in range(1, m + 1)}; p += 2 * m
    blocks.append((row, w))
H = [int(t) for t in L[p + 1:]]; assert int(L[p]) == len(H)
fold = lambda q: q if q <= m else n - q
out = [str(n), a]
for row, w in blocks:
    u = {}
    for s in range(1, m + 1):
        o = {fold(h * s % n) for h in H}
        u[s] = (min(w[q][0] for q in o), max(w[q][1] for q in o))
        assert (u[s][1] - u[s][0]) // 4 <= 3, (row, s, u[s])
    out.append(str(row)); out.append(" ".join("%d %d" % u[s] for s in range(1, m + 1)))
out.append(str(len(H))); out.append(" ".join(map(str, H)))
open(sys.argv[2], "w").write("\n".join(out) + "\n")
