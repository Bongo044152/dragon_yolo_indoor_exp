"""val 全套指標（固定格式，2026-12-23 起每一版都用這張表）。
只看真實畫面 + 人工標註：前後幀間隔 1、原始輸出不平滑、imgsz 960（v0、v0.5 是 640）、conf 0.25（v0 照學長姊 0.05）。
用法: python full_val.py [--md] [--one] 名稱[=資料前綴[:種子]] ...   資料在 report/val_full/<前綴>_s<種子>e<輪>.csv（analysis/val_full/ 產生）
  --one：名稱=單一權重，例 v1.2.5=v1.2.5_s2e98
單張誤差 = 兩端取大 ÷ 標註槳長。漏抓 = 沒輸出；畫錯 = 有輸出但誤差 >10%；正確 = 誤差 ≤4%；中位、p95 只算有輸出的圖。
總分 = 0.30×T001 + 0.20×hard + 0.125×(C03 + B18 + 教室 + B10)，單張封頂 100、漏抓算 100，越低越好。
多權重時每格是同一種子各權重的中位，不同種子用／分開。"""
import collections, csv, glob, os, re, sys, numpy as np
R = os.path.dirname(os.path.abspath(__file__)) + "/../../report/val_full/"
GS = [("沒看過的場景", ["T001", "H01", "教室"]), ("真實難段", ["L005 回槳", "L005 靜止片頭", "L051 靜止片頭"]), ("一般畫面", ["hard", "C03", "B18", "B10", "網路影片 3"])]
N = {"T001": 149, "H01": 24, "教室": 36, "L005 回槳": 77, "L005 靜止片頭": 19, "L051 靜止片頭": 46, "hard": 53, "C03": 119, "B18": 20, "B10": 50, "網路影片 3": 109}
W = {"T001": .30, "hard": .20, "C03": .125, "B18": .125, "教室": .125, "B10": .125}
M = [("漏抓（張）", 0), ("畫錯 >10%（張）", 0), ("正確 ≤4%（張）", 0), ("誤差中位 %", 1), ("誤差 p95 %", 1)]
def grp(s):
    n = int(s.rsplit("_", 1)[1]); k = re.sub(r"_\d+$", "", s)
    if k == "L005": return "L005 靜止片頭" if n <= 51 else "L005 回槳" if 560 <= n <= 1861 else None   # 划完之後不列入
    return "hard" if k.endswith("_hard") else {"L051": "L051 靜止片頭", "online_videos_3": "網路影片 3", "B06": "教室"}.get(k, k)
def load(f):
    G = collections.defaultdict(list)
    for x in csv.DictReader(open(f)):
        if g := grp(x["stem"]): G[g].append(np.inf if x["miss"] == "1" else 100 * max(float(x["e1"]), float(x["e2"])))
    G = {g: np.array(v) for g, v in G.items()}; assert {g: len(v) for g, v in G.items()} == N, (f, {g: len(v) for g, v in G.items()}); r = {}
    for g, e in G.items(): ok = e[np.isfinite(e)]; r[g] = [np.isinf(e).sum(), (ok > 10).sum(), (e <= 4).sum(), *(np.percentile(ok, (50, 95)) if len(ok) else (np.nan, np.nan))]
    r["總分"] = sum(w * np.minimum(G[g], 100).mean() for g, w in W.items()); return r
def fmt(v, k): return "／".join(f"{x:.{k}f}" if k else f"{x:.0f}" if x == int(x) else f"{x:.1f}" for x in v)
if __name__ == "__main__":
    MD, ONE = "--md" in sys.argv, "--one" in sys.argv; D = {}
    for a in [a for a in sys.argv[1:] if a[:2] != "--"]:
        n, _, p = a.partition("="); p = p or n
        if ONE: D[n] = [[load(f"{R}{p}.csv")]]; continue
        p, _, sd = p.partition(":"); D[n] = [[load(f) for f in fs] for s in (sd or "23") if (fs := sorted(glob.glob(f"{R}{p}_s{s}e*.csv")))]
    out = lambda h, rows: print("\n".join(["| " + " | ".join(r) + " |" for r in (h, ["---"] * len(h), *rows)] if MD else ["  ".join(r) for r in (h, *rows)]) + "\n")
    out(["", *D], [["總分", *(fmt([np.median([r["總分"] for r in S]) for S in V], 2) for V in D.values())]])
    for t, gs in GS:
        print(("### " if MD else "== ") + t)
        if MD: print()
        for j, (lab, k) in enumerate(M): out([lab, *D], [[f"{g}（{N[g]}）", *(fmt([np.median([r[g][j] for r in S]) for S in V], k) for V in D.values())] for g in gs])
