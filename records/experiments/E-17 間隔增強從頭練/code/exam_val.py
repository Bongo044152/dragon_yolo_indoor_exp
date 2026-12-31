"""新考題 85 張（2026-12-23）：失敗 = 漏抓（conf<0.25）或畫錯（誤差 >10% 槳長）。預測在 report/exam/pred/*.csv。
用法: python exam_val.py 版本 ...   每格是各 seed 的「漏抓+畫錯」張數（7 個權重平均）"""
import collections, csv, glob, os, re, sys, numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/../.."); WH = np.array([1920, 1080, 1920, 1080.])
T = {os.path.basename(f)[:-4]: np.array(open(f).read().split(), float) * WH for f in glob.glob("data/exam/labels/*.txt")}
Y = {r["name"]: r["why"] for r in csv.DictReader(open("data/exam/manifest.csv"))}
def grp(n): return "靜止片頭" if Y[n] == "static" else "L004 划槳" if n[:4] == "L004" else "L030 平均抽" if Y[n] == "random" else "L030 難題"
E = collections.defaultdict(dict)   # (版本, seed) → 圖 → [(漏抓, 誤差)]
for f in glob.glob("report/exam/pred/*.csv"):
    for r in csv.DictReader(open(f)):
        z = re.fullmatch(r"(.+)_s(\d+)e\d+", r["model"]); t = T[r["name"]]; m = float(r["conf"]) < .25; e = np.nan
        if not m: q = np.array([float(r[c]) for c in ("p1x", "p1y", "p2x", "p2y")]); e = 100 * max(np.hypot(*(q - t)[:2]), np.hypot(*(q - t)[2:])) / np.hypot(*(t[2:] - t[:2]))
        E[z[1], z[2]].setdefault(r["name"], []).append((m, e))
if __name__ == "__main__":
    G = collections.defaultdict(list); [G[grp(n)].append(n) for n in sorted(T)]; V = sys.argv[1:] or sorted({k[0] for k in E})
    print("| 漏抓+畫錯（張） | " + " | ".join(V) + " |\n|" + "---|" * (len(V) + 1))
    f = lambda S, ns: f"{np.mean([[a for a, _ in S[n]] for n in ns], 1).sum():.1f}+{np.mean([[b > 10 for _, b in S[n]] for n in ns], 1).sum():.1f}"
    for g in ("靜止片頭", "L030 難題", "L030 平均抽", "L004 划槳"): print(f"| {g}（{len(G[g])}） | " + " | ".join("／".join(f(E[k], G[g]) for k in sorted(E) if k[0] == v) for v in V) + " |")
    print("| 誤差中位 % | " + " | ".join("／".join(f"{np.nanmedian([b for n in T for _, b in E[k][n]]):.1f}" for k in sorted(E) if k[0] == v) for v in V) + " |")
