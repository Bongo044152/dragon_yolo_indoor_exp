"""微調在 702 張考題的成績：漏抓／>10%（÷當下槳長）／超出容忍／超出容忍 5%／角度 >3°。用法: python score.py [csv]"""
import csv, re, sys, numpy as np
sys.path.insert(0, "analysis/metric"); from full_val import grp, GS; from tol import tol_err
W = np.array([1920, 1080] * 2); G = {(r["set"], r["stem"]): np.array([float(r[k]) for k in ("x1", "y1", "x2", "y2")]) * W for r in csv.DictReader(open("report/val_full/labels_706.csv"))}
vid = lambda s: re.sub(r"(_hard)?_\d+$", "", s); LEN = {k: float(np.hypot(*(g[2:] - g[:2]))) for k, g in G.items()}; ref = {v: np.percentile([LEN[k] for k in G if vid(k[1]) == v], 90) for v in {vid(k[1]) for k in G}}; P = {}
for r in csv.DictReader(open(sys.argv[1] if sys.argv[1:] else "report/finetune/val_ft.csv")):
    k = r["set"], r["stem"]; g = G[k]
    if not r["x1"]: P[r["model"], k] = (1, 0, 0, 0, 0, np.inf); continue
    p = np.array([float(r[c]) for c in ("x1", "y1", "x2", "y2")]) * W; e = 100 * max(np.hypot(*(p - g)[:2]), np.hypot(*(p - g)[2:])) / LEN[k]; t = float(tol_err(p[None, :2], p[None, 2:], g[None, :2], g[None, 2:], ref[vid(k[1])])[0]); a, b = p[2:] - p[:2], g[2:] - g[:2]; d = np.degrees(np.arccos(np.clip(a @ b / np.hypot(*a) / np.hypot(*b), -1, 1))); P[r["model"], k] = (0, e > 10, t > 0, t > 5, d > 3, e)
M = list(dict.fromkeys(m for m, _ in P)); K = [k for k in G if grp(k[1])]; print("欄位：漏抓／>10%／超出容忍／超出5%／角度>3｜中位｜p95")
for x in [z for _, y in GS for z in y] + ["合計"]:
    S = [k for k in K if x == "合計" or grp(k[1]) == x]; print(f"{x}({len(S)})", *[f"{m}: " + "/".join(str(int(sum(P[m, k][i] for k in S))) for i in range(5)) + f" {np.median([P[m, k][5] for k in S]):.2f} {np.percentile([P[m, k][5] for k in S], 95, method='lower'):.1f}" for m in M], sep=" | ")
for m in M: print(m, "失敗：", [(k[1], round(float(P[m, k][5]), 1)) for k in K if P[m, k][0] or P[m, k][1]])
