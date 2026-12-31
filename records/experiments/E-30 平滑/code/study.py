"""平滑窗長和動作速度的關係。真值 = 人工標註。
1) 模擬：val 連續段的軌跡每隔 k 幀抽一點（等於動作快 k 倍），中間那幀的標註不變。
2) 真實：L005、L051 的完整軌跡，在有標註的幀比。
誤差 = 兩端取大 ÷ 槳長（%）。速度 = 槳尖每幀移動 ÷ 槳長（%），取前後 2 幀的中位。"""
import csv, glob, os, re, collections, subprocess
import numpy as np
NAN = np.full(4, np.nan)

def sg(P, i, win, order=2):
    h = win // 2; a = b = i
    while a > max(0, i - h) and not np.isnan(P[a - 1, 0]): a -= 1
    while b < min(len(P) - 1, i + h) and not np.isnan(P[b + 1, 0]): b += 1
    x = np.arange(a, b + 1) - i
    return np.array([np.polyval(np.polyfit(x, P[a:b + 1, c], min(order, b - a)), 0) for c in range(4)])

def speed(P, i):
    L = np.nanmedian([np.hypot(*(p[2:] - p[:2])) for p in P[max(0, i - 2):i + 3]])
    d = [np.hypot(*(P[j + 1, 2:] - P[j, 2:])) for j in range(max(0, i - 2), min(len(P) - 1, i + 2))]
    d = [x for x in d if not np.isnan(x)]
    return 100 * np.median(d) / L if d else np.nan

M = {'raw': lambda P, i, s: P[i], 'sg11': lambda P, i, s: sg(P, i, 11), 'sg9': lambda P, i, s: sg(P, i, 9), 'sg7': lambda P, i, s: sg(P, i, 7),
     'sg5': lambda P, i, s: sg(P, i, 5), 'sg11三次': lambda P, i, s: sg(P, i, 11, 3)}
for th in (2, 3, 4, 6):
    M[f'自適應 11/5 (>{th}%)'] = lambda P, i, s, th=th: sg(P, i, 5 if s > th else 11)
M['自適應 11/7/5 (2%、5%)'] = lambda P, i, s: sg(P, i, 11 if s <= 2 else 7 if s <= 5 else 5)
M['自適應 11/7/原始 (3%、8%)'] = lambda P, i, s: P[i] if s > 8 else sg(P, i, 7 if s > 3 else 11)

def err(q, g): return 100 * max(np.hypot(*(q[:2] - g[:2])), np.hypot(*(q[2:] - g[2:]))) / np.hypot(*(g[2:] - g[:2]))

def samples():
    R = collections.defaultdict(dict)
    for r in csv.DictReader(open('val_pts.csv')):
        m = re.match(r'(.*)_(\d+)$', r['stem'])
        R[m[1]][int(m[2])] = (np.array([float(r[c]) if r[c] else np.nan for c in ('p1x', 'p1y', 'p2x', 'p2y')]), np.array([float(r[c]) for c in ('g1x', 'g1y', 'g2x', 'g2y')]))
    for v, F in R.items():
        for k in (1, 2, 3, 4, 6):
            for t, (p, g) in F.items():
                if np.isnan(p[0]) or not all(t + j * k in F for j in range(-5, 6)) or not all(u in F for u in range(t - 5 * k, t + 5 * k + 1)): continue
                yield f'模擬 x{k}', np.array([F[t + j * k][0] for j in range(-5, 6)]), 5, g
    for v in ('L005', 'L051'):
        T = {int(r['frame']): np.array([float(r[c]) if r['detected'] == '1' else np.nan for c in ('p1x', 'p1y', 'p2x', 'p2y')]) for r in csv.DictReader(open(f'../../report/v125_video/{v}_v1.2.5.csv'))}
        P = np.array([T.get(i, NAN) for i in range(max(T) + 1)])
        vw = int(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width', '-of', 'csv=p=0', f'{os.path.expanduser("~")}/Desktop/share/dragon_line_extracted/{v}.mp4']).decode().strip().strip(','))
        P = P * (SIZE[v][0] / vw)
        for f in sorted(glob.glob(f'../../data/extra_{v}/labels/val/*.txt')):
            i = int(f[-10:-4]); x = open(f).readline().split()
            img = f.replace('/labels/', '/images/').replace('.txt', '.webp')
            if i >= len(P) or np.isnan(P[i, 0]): continue
            W, H = SIZE[v]; g = np.array([float(x[5]) * W, float(x[6]) * H, float(x[8]) * W, float(x[9]) * H])
            yield v, P, i, g

SIZE = {}
for v in ('L005', 'L051'):
    f = sorted(glob.glob(f'../../data/extra_{v}/images/val/*'))[0]
    b = open(f, 'rb').read(40); kind = b[12:16]
    if kind == b'VP8 ': SIZE[v] = (int.from_bytes(b[26:28], 'little') & 0x3fff, int.from_bytes(b[28:30], 'little') & 0x3fff)
    elif kind == b'VP8L': n = int.from_bytes(b[21:25], 'little'); SIZE[v] = ((n & 0x3fff) + 1, ((n >> 14) & 0x3fff) + 1)
    else: SIZE[v] = (int.from_bytes(b[24:27], 'little') + 1, int.from_bytes(b[27:30], 'little') + 1)

S = []
for src, P, i, g in samples():
    s = speed(P, i); S.append((src, s, {n: err(f(P, i, s), g) for n, f in M.items()}))
print('圖片尺寸', SIZE, '| 樣本', collections.Counter(x[0] for x in S))
def table(title, groups):
    print(f'\n{title}\n方法'.ljust(28) + ''.join(f'{k}({len(v)})'.rjust(18) for k, v in groups.items()))
    for n in M:
        print(n.ljust(26) + ''.join(f'{np.median([x[2][n] for x in v]):.2f} / {np.percentile([x[2][n] for x in v], 95):.2f} / {sum(x[2][n] > 4 for x in v)}'.rjust(18) if v else '-'.rjust(18) for v in groups.values()))
print('\n格式：中位 / p95 / >4% 張數')
bins = [(0, 2), (2, 4), (4, 8), (8, 999)]
table('依速度（模擬 + 真實）', {f'{a}-{b}%': [x for x in S if a <= x[1] < b] for a, b in bins})
table('依來源', {k: [x for x in S if x[0] == k] for k in ('模擬 x1', '模擬 x3', '模擬 x6', 'L005', 'L051')})
for v in ('L005', 'L051', 'X01', 'V1'):
    r = list(csv.DictReader(open(f'../../report/v125_video/{v}_v1.2.5.csv')))
    P = np.array([[float(x[c]) if x['detected'] == '1' else np.nan for c in ('p1x', 'p1y', 'p2x', 'p2y')] for x in r]); sp = np.array([speed(P, i) if not np.isnan(P[i, 0]) else np.nan for i in range(len(P))]); sp = sp[~np.isnan(sp)]
    print(v, '速度分布 中位/p90/p99', np.percentile(sp, [50, 90, 99]).round(1), '| >4% 的幀', f'{np.mean(sp > 4):.0%}')
