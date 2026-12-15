import re, sys, glob, os
d = sys.argv[1]
units = sorted({os.path.basename(f).split('.')[0] for f in glob.glob(d + '/c*_p*.pairs_check.log')},
               key=lambda u: tuple(int(x) for x in re.findall(r'\d+', u)))
T = dict(units=0, empty=0, pairs_exact=0, engine_pairs=0, missing=0, extra=0, pairs_tested=0,
         sampled_pairs=0, systems=0, mismatches=0, T=0, I=0, C=0, X=0, cands=0, counters_same=0)
mm = 1e9; ex = 0.0; ties = 0
for u in units:
    pc = open(f'{d}/{u}.pairs_check.log').read(); sc = open(f'{d}/{u}.systems_check.log').read()
    r = dict(re.findall(r'(\w+)=([-\d.e+]+)', pc.split('RESULT')[1]))
    s = re.search(r'pairs=(\d+) systems=(\d+) verdicts=(\{.*?\}).*mismatches=(\d+)', sc)
    v = eval(s.group(3)); cand = int(re.search(r'engine_candidates=(\d+)', sc).group(1))
    tested = int(re.search(r'pairs of the unit tested: (\d+)', pc).group(1))
    def cnt(f):
        return [l for l in open(f).read().splitlines() if re.match(r'^   (D rows|A rows under|pairs \(A|patterns|nullity-capped)|.*solutions written', l)]
    same = [re.sub(r', [0-9.]+s$', '', l) for l in cnt(f'{d}/{u}.pinned.log')] == [re.sub(r', [0-9.]+s$', '', l) for l in cnt(f'{d}/{u}.dump.log')]
    pe, ep = int(r['pairs_exact']), int(r['engine_pairs'])
    print(f"{u}: pairs tested {tested}, exact {pe}, engine {ep}, missing {r['missing_from_engine']}, extra {r['engine_extra']}, "
          f"max excess {r['extra_max_excess']}, min margin {r['min_margin']}; sampled pairs {s.group(1)}, systems {s.group(2)} {v}, "
          f"candidates {cand}, mismatches {s.group(4)}; counters identical {same}")
    T['units'] += 1; T['empty'] += ep == 0 and pe == 0
    T['pairs_exact'] += pe; T['engine_pairs'] += ep; T['missing'] += int(r['missing_from_engine']); T['extra'] += int(r['engine_extra'])
    T['pairs_tested'] += tested
    T['sampled_pairs'] += int(s.group(1)); T['systems'] += int(s.group(2)); T['mismatches'] += int(s.group(4)); T['cands'] += cand
    for k in 'TICX': T[k] += v.get(k, 0)
    T['counters_same'] += same
    if pe: mm = min(mm, float(r['min_margin']))
    ex = max(ex, float(r['extra_max_excess'])); ties += int(r['d_ties'])
print('TOTAL', T, 'min_margin', mm, 'max_extra_excess', ex, 'd_ties', ties)
