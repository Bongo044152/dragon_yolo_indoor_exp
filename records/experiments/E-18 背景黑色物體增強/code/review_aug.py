"""背景增強復盤（2026-12-24）：用極端值（漏抓＋畫錯 >10%）重看 v1.2.5、背景增強、幽靈線、hb，並看補線、丟掉再補之後剩多少。用法: python review_aug.py"""
import collections, csv, glob, os, re, sys, numpy as np
D = os.path.dirname(os.path.abspath(__file__)); os.chdir(D + "/../.."); sys.path[:0] = [D + "/../curve_cmp", D + "/../metric"]
from compare import curve
from rescue import reject
import full_val as F
GR = {"沒看過": ["T001", "H01", "教室"], "回槳": ["L005 回槳"], "靜止片頭": ["L005 靜止片頭", "L051 靜止片頭"], "一般": ["hard", "C03", "B18", "B10", "網路影片 3"]}
print("val 702 張極端值，漏＋錯（同種子各權重平均）")
for v in ("v1.2", "v1.2.5", "aug1", "ghost", "hb"):
    for s in "234":
        R = [F.load(f) for f in sorted(glob.glob(f"report/val_full/{v}_s{s}e*.csv"))]
        if R: g = lambda G: "%.1f+%.1f" % tuple(np.mean([[sum(r[x][i] for x in G) for i in (0, 1)] for r in R], 0)); print(f"{v:7s} s{s} n={len(R)} 總分 {np.median([r['總分'] for r in R]):.2f} 全部 {g(F.N)}｜" + "｜".join(f"{k} {g(G)}" for k, G in GR.items()))
G = {int(f[-10:-4]): np.array([float(open(f).read().split()[j]) for j in (5, 6, 8, 9)]) * [1920, 1080, 1920, 1080] for f in glob.glob("data/extra_L005*/labels/val/*.txt")}; ks = [k for k in sorted(G) if 560 <= k <= 1860]
err = lambda p, g: np.inf if np.isnan(p[0]) else 100 * max(np.hypot(*(p - g)[:2]), np.hypot(*(p - g)[2:])) / np.hypot(*(g[2:] - g[:2]))
M, C = {}, {}
def add(f, pat, name):
    for r in csv.DictReader(open(f)):
        i = int(r["frame"]) - 560; z = re.fullmatch(pat, r["model"])
        if not z or r["stride"] != "1" or not 0 <= i < 1301: continue
        k = (name, z[1], r["model"]); P = M.setdefault(k, np.full((1301, 4), np.nan)); c = C.setdefault(k, np.zeros(1301))
        if r["p1x"] and float(r["conf"]) >= .25: P[i] = [float(r[x]) for x in ("p1x", "p1y", "p2x", "p2y")]; c[i] = float(r["conf"])
for s in "23":
    add(f"report/aug_bg/evbg/deep/L005_{s}.csv", r"o(\d)e\d+", "v1.2.5"); add(f"report/aug_bg/evbg/deep/L005_{s}.csv", r"b(\d)e\d+", "背景增強"); add(f"report/aug_ghost/evg/deep/L005_{s}.csv", r"g(\d)e\d+", "幽靈線"); add(f"report/L005rec/deepx/L005_hb_s{s}.csv", r"hb_s(\d)e\d+", "hb")
    if os.path.exists(f := f"report/cap/ev/deep/L005_{s}.csv"): add(f, r"v(\d)e\d+", "v1.2")
A = collections.defaultdict(list)
for k, P in M.items():
    f = lambda Q: np.array([err(Q[x - 560], G[x]) for x in ks]); e, a, b = f(P), f(curve(P)[0]), f(curve(reject(P, C[k])[0])[0]); A[k[:2]].append([np.isinf(e).sum(), (np.isfinite(e) & (e > 10)).sum(), (a > 10).sum(), (b > 10).sum(), np.isnan(P[:, 0]).sum()])
print("\nL005 回槳 77 張：漏 錯 合計 → 補線後畫錯 → 丟掉再補後畫錯 ｜ 整段 1,301 幀漏抓")
for k in sorted(A): x = np.array(A[k]); print(f"{k[0]:6s} s{k[1]} n={len(x)}  {x[:, 0].mean():.1f} {x[:, 1].mean():.1f} {x[:, :2].sum(1).mean():.1f} → {x[:, 2].mean():.1f} → {x[:, 3].mean():.1f} ｜ {x[:, 4].mean():.0f}")
