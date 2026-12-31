# 各組 2 seed × 7 權重。誤差 = 兩端取大（% 槳長），漏抓算 100。用法: python score.py（讀 ../aug_bg/evbg、../joint/ev、ev）
import csv, glob, os, re, collections
import numpy as np
R = os.path.dirname(os.path.abspath(__file__)) + '/..'
def rows(d, pat):
    return {os.path.basename(f)[:-8]: {(x['stem'], x['stride']): (100.0 if x['miss'] == '1' else min(100, 100 * max(float(x['e1']), float(x['e2']))), int(x['miss'])) for x in csv.DictReader(open(f))} for f in glob.glob(f'{R}/{d}/{pat}_val.csv')}
V = {}; X = {'L005': {}, 'L051': {}}
for d in ('aug_bg/evbg', 'joint/ev', 'cap/ev', 'cap/eveq'):
    a, b = rows(d + '/val', '*'), rows(d + '/b06', '*')
    for m in a: V.setdefault(m, a[m] | b[m])
    for v in X: X[v].update(rows(f'{d}/{v}', '*'))
def grp(s):
    k = re.sub(r'_\d+$', '', s)
    return 'hard' if k.endswith('_hard') else {'online_videos_3': '網路3', 'C03': 'c03', 'B10': 'b10', 'B18': 'b18', 'B06': '教室', 'H01': 'H01'}.get(k, k)
S = {n: [f'{p}{s}e{e}' for s in '23' for e in range(86, 99, 2)] for n, p in (('v13(1994)', 'v'), ('cap100(1238)', 'c100s'), ('cap50(733)', 'c50s'), ('cap100-160輪', 'q100s'), ('cap50-272輪', 'q50s'), ('背景增強', 'b'), ('聯合', 'j'))}
S = {n: [m for m in l if m in V] for n, l in S.items()}
base = next(iter(V[S['背景增強'][0]] and [sorted(s for s, t in V[S['背景增強'][0]] if t == '1')])); G = collections.defaultdict(list)
for s in base: G[grp(s)].append(s)
G['全部560'] = base
def stat(m, l, st='1'):
    e = np.array([V[m][(s, st)][0] for s in l]); return np.array([e.mean(), (e > 4).mean() * 100, np.percentile(e, 95), sum(V[m][(s, st)][1] for s in l)])
W = {'T001': .30, 'hard': .20, 'c03': .125, 'b18': .125, '教室': .125, 'b10': .125}
score = lambda m: sum(w * stat(m, G[g])[0] for g, w in W.items())
print('各組權重數', {n: len(l) for n, l in S.items()}, '\n\n總分 中位（最好～最差）')
for n, l in S.items():
    for s in '23':
        v = [score(m) for m in l if re.search(f'{s}e\\d+$', m)]
        print(f'  {n} s{s} {np.median(v):.2f} ({min(v):.2f}～{max(v):.2f})')
rng = np.random.default_rng(0)
def cmp(a, b):
    print(f'\n== {b} 對 {a}：組 張 | >4% / p95 / 漏(14 權重合計) 前 → 後 | >4% 差 95% 區間(百分點)')
    for g, l in G.items():
        x = np.array([stat(m, l) for m in S[a]]); y = np.array([stat(m, l) for m in S[b]])
        d = np.mean([[V[m][(s, '1')][0] > 4 for s in l] for m in S[b]], 0) * 100 - np.mean([[V[m][(s, '1')][0] > 4 for s in l] for m in S[a]], 0) * 100
        ci = np.percentile(d[rng.integers(0, len(l), (4000, len(l)))].mean(1), [2.5, 97.5])
        print(f'{g} {len(l)} | {x[:,1].mean():.2f}/{np.median(x[:,2]):.2f}/{int(x[:,3].sum())} → {y[:,1].mean():.2f}/{np.median(y[:,2]):.2f}/{int(y[:,3].sum())} | {d.mean():+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]')
cmp('v13(1994)', 'cap100-160輪'); cmp('v13(1994)', 'cap50-272輪')
print('\n三幀相同漏抓中位（張/560）', {n: int(np.median([stat(m, base, '0')[3] for m in l])) for n, l in S.items()})
for v in X:
    print(v, '標註幀 >4% / 漏（14 權重合計）', {n: (sum(e > 4 for m in l for (s, t), (e, x) in X[v].get(m, {}).items() if t == '1'), sum(x for m in l for (s, t), (e, x) in X[v].get(m, {}).items() if t == '1'), sum(m in X[v] for m in l)) for n, l in S.items()})
P = collections.defaultdict(lambda: collections.defaultdict(dict))
for f in glob.glob(f'{R}/aug_bg/evbg/deep/*.csv') + glob.glob(f'{R}/joint/ev/deep/*.csv') + glob.glob(f'{R}/cap/ev/deep/*.csv') + glob.glob(f'{R}/cap/eveq/deep/*.csv'):
    v = re.sub(r'_[23]\.csv$', '', os.path.basename(f))
    for x in csv.DictReader(open(f)):
        if float(x['conf']) >= .25: P[v][x['model']][int(x['frame'])] = 1
print('\n逐幀漏抓中位（最少～最多），無標註')
for v in ('L005', 'L051', 'L030_start', 'L018_start', 'L052_start'):
    lo, hi = {'L005': (560, 1860), 'L051': (1, 400)}.get(v, (1, 1800))
    out = []
    for n, l in S.items():
        mi = [(hi - lo + 1) - sum(lo <= f <= hi for f in P[v][m]) for m in l if m in P[v]]
        if mi: out.append(f'{n} {int(np.median(mi))}({min(mi)}～{max(mi)}) n={len(mi)}')
    print(v, ' | '.join(out))
