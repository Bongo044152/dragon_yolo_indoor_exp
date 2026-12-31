"""L005 划槳段每一幀（560～1860，共 1301 幀）的失敗率。真值：沒有人工標註的幀用「其他版本權重的中位位置」。
p1 有兩種點法（T 型握把的端面／和槳桿交會處，差約 22 px），所以沿槳往內 6% 以內不算錯。
用法: python l005_full.py [名稱=檔案glob ...]   內建版本之外可再加新 csv（model 欄 = 名稱_s<seed>e<輪>）"""
import collections, csv, glob, re, sys, os
import numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/../..")
GRP = {"v1.2": r"v", "v1.2.5": r"o", "aug1": r"b", "ghost": r"g", "eq100": r"q100s", "eq50": r"q50s", "cap100": r"c100s", "cap50": r"c50s", "joint": r"j", "ctrl": r"c", "st4": r"s", "ttt": r"t"}
F = [f"report/{d}/deep/L005_{s}.csv" for s in "23" for d in ("aug_bg/evbg", "aug_ghost/evg", "cap/ev", "cap/eveq", "joint/ev")] + [f"report/stride2/{z}{s}.csv" for s in "23" for z in ("evst/deep/L005_c", "evst/deep/L005_s", "evttt/deep/L005_t")]
X = glob.glob("report/L005rec/deepx/*.csv")
D = {}
def add(f, new):
    for r in csv.DictReader(open(f)):
        if r["stride"] != "1" or not 560 <= int(r["frame"]) <= 1860: continue
        m = r["model"]
        if not new:
            k = next((v for v, p in GRP.items() if re.fullmatch(p + r"\d+e\d+", m)), None)
            if not k: continue
            m = f"{k}|{re.match(GRP[k] + r'(\d+)e', m)[1]}|{m}"
        else:
            z = re.fullmatch(r"(va|vt)(\d)e\d+", m); k, s = ({"va": "v12", "vt": "vtest"}[z[1]], z[2]) if z else re.fullmatch(r"(.+)_s(\d+)e\d+", m).groups(); m = f"{k}|{s}|{m}"
        a = D.setdefault(m, np.full((1301, 5), np.nan))
        if r["p1x"]: a[int(r["frame"]) - 560] = [float(r[c]) for c in ("conf", "p1x", "p1y", "p2x", "p2y")]
for f in F: add(f, 0)
for f in X: add(f, 1)
fam = collections.defaultdict(list)
for m in D: v, s, _ = m.split("|"); fam[v, s].append(m)
f0 = np.arange(560, 1861); W = np.array([1920, 1080, 1920, 1080.]); G = {}
for f in glob.glob("data/extra_L005*/labels/val/*.txt"):
    n = int(f[-10:-4]); v = open(f).read().split()
    if 560 <= n <= 1860: G[n] = np.array([float(v[j]) for j in (5, 6, 8, 9)]) * W
REC = np.zeros(1301, bool)
for a, b in ((619, 661), (769, 812), (921, 957), (1091, 1110), (1225, 1285), (1372, 1401), (1654, 1686), (1796, 1825)): REC |= (f0 >= a) & (f0 <= b)
NEW = np.isin(f0, [int(x[-10:-4]) for x in glob.glob("data/extra_L005r/labels/val/*.txt")])
RUNS = [k for k in fam]
def cons(skip):   # 每個 run 先取中位，再取 run 間中位，避免權重數多的版本佔便宜；排除被評的版本
    return np.nanmedian(np.stack([np.nanmedian(np.stack([np.where(D[m][:, :1] >= .25, D[m][:, 1:], np.nan) for m in fam[k]]), 0) for k in RUNS if k[0] != skip]), 0)
def ev(ms, C):
    q = np.stack([D[m] for m in ms]); L = np.hypot(C[:, 2] - C[:, 0], C[:, 3] - C[:, 1]); u = (C[:, 2:] - C[:, :2]) / L[:, None]
    miss = ~(q[:, :, 0] >= .25); d1 = (q[:, :, 1:3] - C[:, :2]) / L[:, None]; d2 = (q[:, :, 3:5] - C[:, 2:]) / L[:, None]
    al = (d1 * u).sum(-1); per = d1[..., 0] * u[:, 1] - d1[..., 1] * u[:, 0]; al = np.where(al > 0, np.maximum(al - .06, 0), al); e1 = np.hypot(al, per); e2 = np.hypot(d2[..., 0], d2[..., 1]); s2 = (d2 * u).sum(-1)
    return miss, ~miss & (e1 > .1), ~miss & (e2 > .1), ~miss & (np.abs(s2 + .15) < .07) & (np.abs(d2[..., 0] * u[:, 1] - d2[..., 1] * u[:, 0]) < .05)
if __name__ == "__main__":
    import warnings; warnings.simplefilter("ignore"); C = cons(None); e = [np.hypot(*(C[n - 560][2:] - q[2:])) / np.hypot(*(q[2:] - q[:2])) * 100 for n, q in G.items()]
    print(f"run 數 {len(RUNS)}；共識槳尖對人工標註 誤差中位 {np.median(e):.1f}% p90 {np.percentile(e, 90):.1f}% 最大 {max(e):.1f}%；回槳 {REC.sum()} 幀，其中新標 {(REC & NEW).sum()}")
    print("\n| 版本 | seed | 回槳失敗 % | 漏抓 | 握把錯 | 槳尖錯 | 槳尖停在膠帶附近 | 失敗（不含新標 41 幀） | 其餘划槳段失敗 |\n|" + "---|" * 9)
    for v, s in sorted(RUNS):
        m, a, b, t = ev(fam[v, s], cons(v)); bad = m | a | b; r = REC & ~np.isin(f0, [n for n in G if n not in f0[NEW]]) if 0 else REC
        print(f"| {v} | {s} | {100*bad[:, r].mean():.1f} | {100*m[:, r].mean():.1f} | {100*a[:, r].mean():.1f} | {100*b[:, r].mean():.1f} | {100*t[:, r].mean():.1f} | {100*bad[:, r & ~NEW].mean():.1f} | {100*bad[:, ~REC].mean():.2f} |")
