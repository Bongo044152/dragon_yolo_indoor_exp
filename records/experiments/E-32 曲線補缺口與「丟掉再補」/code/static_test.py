"""曲線補缺口、丟掉再補，對靜止片頭有沒有用：L005、L051 片頭人工標註，逐個現成整支推論。"""
import csv, os, sys, glob, numpy as np
sys.path[:0] = ["analysis/curve_cmp", "analysis/trail"]; from compare import curve; from rescue import reject
W = np.array([1920, 1080] * 2); G = {}
for r in csv.DictReader(open("report/val_full/labels_706.csv")):
    if r["stem"].startswith(("L005_0000", "L051_0000")): G[r["stem"]] = np.array([float(r[k]) for k in ("x1", "y1", "x2", "y2")]) * W
print({v: sorted(int(s[-6:]) for s in G if s.startswith(v)) for v in ("L005", "L051")})
def score(P, v):
    e = [100 * max(np.hypot(*(P[int(s[-6:])] - g)[:2]), np.hypot(*(P[int(s[-6:])] - g)[2:])) / np.hypot(*(g[2:] - g[:2])) for s, g in G.items() if s.startswith(v)]
    return f"漏 {int(np.isnan(e).sum())} 錯 {int((np.array(e) > 10).sum())}"
for f in sorted(glob.glob("report/curve_cmp/*.csv")):
    R = list(csv.DictReader(open(f)))
    if not R or not {"frame", "conf", "p1x", "p2y"} <= set(R[0]): continue
    ms = {r.get("model", "") for r in R}
    for m in sorted(ms):
        S = [r for r in R if r.get("model", "") == m]; n = 400; P = np.full((n, 4), np.nan); C = np.zeros(n)
        for r in S:
            i = int(r["frame"])
            if 0 <= i < n and r["p1x"] and float(r["conf"] or 0) >= .25: P[i] = [float(r[c]) for c in ("p1x", "p1y", "p2x", "p2y")]; C[i] = float(r["conf"])
        v = "L051" if "L051" in f else "L005" if "L027" not in f else None
        if not v: continue
        miss = np.isnan(P[:, 0]); runs = []; k = 0
        for x in list(miss[:max(int(s[-6:]) for s in G if s.startswith(v)) + 1]) + [False]:
            if x: k += 1
            elif k: runs.append(k); k = 0
        Q, o = reject(P, C, .10); print(os.path.basename(f), m, v, "原本", score(P, v), "｜補", score(curve(P)[0], v), "｜丟再補", score(curve(Q)[0], v), "｜片頭缺口長度", runs[:12])
