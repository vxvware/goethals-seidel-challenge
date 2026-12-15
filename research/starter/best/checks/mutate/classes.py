"""equiv-v1 class counter for best-matrix output lines; also checks every quadruple."""
import sys
from math import gcd
def load(f):
    Q=[]
    for line in open(f):
        w=line.split()
        if len(w)==4 and all(set(x)<=set('+-') for x in w): Q.append([[1 if c=='+' else -1 for c in x] for x in w])
    return Q
def paf(x,k): n=len(x); return sum(x[j]*x[(j+k)%n] for j in range(n))
def check(q):
    a,b,c,d=q; n=len(a)
    sk=lambda x: x[0]==1 and all(x[-j]==-x[j] for j in range(1,n))
    return sk(a) and sk(b) and sk(c) and all(d[-j]==d[j] for j in range(n)) and all(sum(paf(x,k) for x in q)==0 for k in range(1,n))
def canon(q):
    n=len(q[0]); best=None
    for t in range(1,n):
        if gcd(t,n)!=1: continue
        r=[[x[(t*j)%n] for j in range(n)] for x in q]
        sk=sorted(min(tuple(x),tuple(x[(-j)%n] for j in range(n))) for x in r[:3])
        d=r[3]; d=d if sum(d)>0 else [-v for v in d]
        key=(tuple(sk),tuple(d))
        if best is None or key<best: best=key
    return best
if __name__ == '__main__':
  for f in sys.argv[1:]:
    Q=load(f); ok=all(check(q) for q in Q); print(f, 'quadruples',len(Q),'all valid',ok,'classes',len({canon(q) for q in Q}))
