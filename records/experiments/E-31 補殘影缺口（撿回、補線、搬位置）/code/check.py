"""驗補漏：L005 划槳段（全部現成模型）與網路影片 3（沒練過它的模型）。用法: python check.py"""
import csv, glob, os, sys, warnings
import numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/../.."); sys.path[:0] = ["analysis/metric", "analysis/trail"]; warnings.simplefilter("ignore")
import l005_full as L
from fill import fill
print("L005 回槳 %（漏／錯／對），每個種子 7 個（或 3 個）權重平均\n| 模型 | 原本 | 只撿回 | 撿回＋補線 | 補的那些幀裡對的比例 |\n" + "|---" * 5 + "|"); S = []
for v, s in sorted(L.RUNS):
    if v not in ("v1.2", "v1.2.5", "xgrs", "xnet", "hb", "ng", "kn", "lz", "vz", "vk", "v1", "v0.7"): continue
    C = L.cons(v); keep = {m: L.D[m] for m in L.fam[v, s]}; row = []; src = {}
    for st in (0, 1, 2):
        for m in keep: L.D[m], src[m] = fill(keep[m], st) if st else (keep[m], None)
        a, b, c, _ = L.ev(L.fam[v, s], C); w = b | c; row.append((100 * a[:, L.REC].mean(), 100 * w[:, L.REC].mean(), 100 * (~a & ~w)[:, L.REC].mean(), 100 * (a | w)[:, ~L.REC].mean()))
    z = np.stack([src[m] for m in L.fam[v, s]]) > 0; good = (~a & ~w)[z]; S.append((v, s, row)); L.D.update(keep)
    print(f"| {v} s{s} | " + " | ".join("%.1f／%.1f／%.1f" % r[:3] for r in row) + f" | {good.sum()}/{z.sum()} |")
print("L005 其餘划槳段失敗 %：原本 → 補後", {f"{v}s{s}": "%.2f→%.2f" % (r[0][3], r[2][3]) for v, s, r in S})
T = {}
for f in glob.glob("report/weak/real/k1/*.txt"): x = np.array(open(f).read().split(), float); T[int(f[-10:-4])] = x[[5, 6, 8, 9]] * [1920, 1080, 1920, 1080]
R = list(csv.DictReader(open("report/shake/align/web3.csv"))); print("\n網路影片 3（109 張人工標註，漏／錯／對）")
for m in ("xnet_s2", "xnet_s3"):
    q = np.full((266, 5), np.nan)
    for r in R:
        if r["model"] == m and r["p1x"]: q[int(r["frame"]) + 1] = [float(r[c]) for c in ("conf", "p1x", "p1y", "p2x", "p2y")]
    for n, p in (("原本", q), ("只撿回", fill(q, 1)[0]), ("撿回＋補線", fill(q)[0])):
        e = {t: 100 * max(np.hypot(*(p[t, 1:] - g)[:2]), np.hypot(*(p[t, 1:] - g)[2:])) / np.hypot(*(g[2:] - g[:2])) if p[t, 0] >= .25 else None for t, g in T.items()}; w = [x for x in e.values() if x is not None]
        print(m, n, f"{109 - len(w)}／{sum(x > 10 for x in w)}／{sum(x <= 10 for x in w)}", "誤差中位 %.1f" % np.median(w))
