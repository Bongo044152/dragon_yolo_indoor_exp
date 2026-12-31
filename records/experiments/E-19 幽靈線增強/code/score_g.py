"""幽靈線（g）對第一版背景增強（b）、v15（o）。誤差 = 兩端取大（% 槳長），漏抓算 100。用法: python score_g.py [其他組的目錄 前綴 名稱 輪數起 迄 ...]"""
import csv, glob, os, re, sys, collections
import numpy as np
R = os.path.dirname(os.path.abspath(__file__)); A = os.path.dirname(R)
D = {'v15': (A + '/aug_bg/evbg', 'o', range(86, 99, 2)), '第一版增強': (A + '/aug_bg/evbg', 'b', range(86, 99, 2)), '幽靈線': (R + '/evg', 'g', range(142, 155, 2))}
a = sys.argv[1:]
for i in range(0, len(a), 5): D[a[i + 2]] = (a[i], a[i + 1], range(int(a[i + 3]), int(a[i + 4]) + 1, 2))
def load(d, k, m):
    f = f'{d}/{k}/{m}_val.csv'
    return {(x['stem'], x['stride']): (100.0 if x['miss'] == '1' else min(100, 100 * max(float(x['e1']), float(x['e2']))), int(x['miss'])) for x in csv.DictReader(open(f))} if os.path.exists(f) else None
V, X, S, P = {}, {'L005': {}, 'L051': {}}, {}, collections.defaultdict(lambda: collections.defaultdict(dict))
for n, (d, p, es) in D.items():
    S[n] = []
    for s in '23':
        for e in es:
            m = f'{p}{s}e{e}'; v, b = load(d, 'val', m), load(d, 'b06', m)
            if v is None or b is None: continue
            V[m] = v | b; S[n].append(m)
            for k in X: X[k][m] = load(d, k, m) or {}
    for f in glob.glob(d + '/deep/*.csv'):
        v = re.sub(r'_[a-z]?[23]\.csv$', '', os.path.basename(f))
        for x in csv.DictReader(open(f)):
            if x['model'] in S[n] and float(x['conf']) >= .25: P[v][x['model']][int(x['frame'])] = np.array([float(x[c]) for c in ('p1x', 'p1y', 'p2x', 'p2y')])
def grp(s):
    k = re.sub(r'_\d+$', '', s); return 'hard' if k.endswith('_hard') else {'online_videos_3': '網路3', 'C03': 'c03', 'B10': 'b10', 'B18': 'b18', 'B06': '教室'}.get(k, k)
base = sorted(s for s, t in next(iter(V.values())) if t == '1'); G = collections.defaultdict(list)
for s in base: G[grp(s)].append(s)
G['全部'] = base
E = lambda m, l, st='1': np.array([V[m][(s, st)][0] for s in l])
gt4 = lambda m, l, st='1': (E(m, l, st) > 4).mean() * 100
score = lambda m: sum(w * E(m, G[g]).mean() for g, w in {'T001': .30, 'hard': .20, 'c03': .125, 'b18': .125, '教室': .125, 'b10': .125}.items())
q = lambda v: f'{np.median(v):.2f}（{min(v):.2f}～{max(v):.2f}）'
sd = lambda n, s: [m for m in S[n] if re.search(rf'{s}e\d+$', m)]
print('總分 中位（最好～最差）'); [print(f'  {n} s{s} {q([score(m) for m in sd(n, s)])}') for n in S for s in '23' if sd(n, s)]
rng = np.random.default_rng(0); base_n = '第一版增強'
print('\n>4% 平均；最後是對第一版的差（百分點，95% 區間，抽圖）')
for g, l in G.items():
    o = [f'{n} {np.mean([gt4(m, l) for m in S[n]]):.2f}' for n in S]; F = lambda n: np.mean([E(m, l) > 4 for m in S[n]], 0) * 100
    for n in list(S)[2:]: d = F(n) - F(base_n); c = np.percentile(d[rng.integers(0, len(l), (3000, len(l)))].mean(1), [2.5, 97.5]); o.append(f'{n}差 {d.mean():+.2f} [{c[0]:+.2f},{c[1]:+.2f}]')
    print(f'  {g} {len(l)} |', ' | '.join(o), '| 漏', {n: sum(V[m][(s, "1")][1] for m in S[n] for s in l) for n in S})
print('\n間隔 ±2／±4 >4% 中位；三幀相同漏抓%'); [print(f'  {n}', *(f'{np.median([gt4(m, base, k) for m in S[n]]):.2f}' for k in '24'), f'{np.median([np.mean([V[m][(s, "0")][1] for s in base]) for m in S[n]]) * 100:.1f}') for n in S]
for k in X: print(k, '標註幀 >4% 張中位／漏中位', {n: tuple(float(np.median([sum(v[j] > t for (s, z), v in X[k][m].items() if z == '1') for m in S[n]])) for j, t in ((0, 4), (1, 0))) for n in S})
print('\n逐幀漏抓中位（最少～最多）s2 | s3；離群 = 離全部權重中位 >10% 槳長的幀')
for v, (lo, hi) in {'L005': (560, 1860), 'L051': (1, 400), 'L030_start': (1, 1800), 'L018_start': (1, 1800), 'L052_start': (1, 1800)}.items():
    fr = range(lo, hi + 1); W = P[v]; med = {f: np.median([w[f] for w in W.values() if f in w], 0) for f in fr if any(f in w for w in W.values())}
    if not med: continue
    L = np.median([np.linalg.norm(z[:2] - z[2:]) for z in med.values()]); top = max(max(w) for w in W.values()); fr = [f for f in fr if f <= top]
    for n in S:
        o = []
        for s in '23':
            ms = [m for m in sd(n, s) if m in W]
            if ms: mi = [sum(f not in W[m] for f in fr) for m in ms]; wr = [sum(max(np.linalg.norm(W[m][f][:2] - med[f][:2]), np.linalg.norm(W[m][f][2:] - med[f][2:])) > .1 * L for f in fr if f in W[m]) for m in ms]; o.append(f'漏 {int(np.median(mi))}（{min(mi)}～{max(mi)}） 離群 {int(np.median(wr))}')
        print(f'  {v} {len(fr)} 幀 {n}:', ' | '.join(o))
print('\n各權重：總分 | 全部>4%張 T001 H01 教室 | ±4 >4% | L005回槳漏 | L005標註>4% | L051標註>4%／漏 | 開頭漏 L030 L018 L052')
for m in ['o2e98'] + [m for n in list(S)[1:] for m in S[n]]:
    n = lambda g: int((E(m, G[g]) > 4).sum()); c = lambda k, j, t: sum(v[j] > t for (s, z), v in X[k][m].items() if z == '1'); mi = lambda v, r: sum(f not in P[v][m] for f in r) if m in P[v] else -1
    print(f'  {m} | {score(m):.2f} | {n("全部")} {n("T001")} {n("H01")} {n("教室")} | {gt4(m, base, "4"):.1f} | {mi("L005", range(560, 1861))} | {c("L005", 0, 4)} | {c("L051", 0, 4)}/{c("L051", 1, 0)} |', *(mi(v, range(1, max(max(w) for w in P[v].values()) + 1)) if P[v] else '-' for v in ('L030_start', 'L018_start', 'L052_start')))
