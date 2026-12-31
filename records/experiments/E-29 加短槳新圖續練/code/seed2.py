"""seed 2 為什麼把靜止槳尖畫短：各考題的槳尖沿槳偏移、L027 兩個 seed 的長度比、L005 片頭疊圖。"""
import collections, csv, cv2, numpy as np
W = np.array([1920, 1080] * 2); G = {r["stem"]: np.array([float(r[k]) for k in ("x1", "y1", "x2", "y2")]) for r in csv.DictReader(open("report/val_full/labels_706.csv"))}; G = {s: q * W if q.max() <= 1.5 else q for s, q in G.items()}
P = collections.defaultdict(dict)
for f in ("val_hb2", "val_ft", "val_cs_s2", "val_cs_s3", "val_co_s2", "val_co_s3", "val_nt_s2", "val_ot_s2", "val_nt_s3", "val_sc_s2", "val_sc_s3", "val_sn_s2", "val_sn_s3", "val_sb_s2", "val_sb_s3"):
    for r in csv.DictReader(open(f"report/finetune/{f}.csv")):
        if r["x1"] and r["model"][:2] in ("hb", "cs", "co", "nt", "ot", "sn", "sb", "ca", "cb", "sc"): P[r["model"]][r["stem"]] = (np.array([float(r[k]) for k in ("x1", "y1", "x2", "y2")]) * W, float(r["conf"]))
grp = lambda s: "L005片頭" if s.startswith("L005_0000") else "L005回槳" if s.startswith("L005") else "L051片頭" if s.startswith("L051") else "T001" if s.startswith("T001") else "H01" if s.startswith("H01") else "其他"
M = ["hb_s2", "cs_s2e3", "cs_s2e6", "cs_s2e9", "hb_s3", "cs_s3e3", "cs_s3e6", "cs_s3e9", "co_s2e3", "co_s2e6", "co_s2e9", "co_s3e9", "nt_s2e3", "nt_s2e6", "nt_s2e9", "ot_s2e3", "ot_s2e6", "ot_s2e9", "nt_s3e9", "sc_s2e9", "sc_s3e9", "sn_s2e42", "sn_s3e42", "sb_s2e43", "sb_s3e43"]
print("槳尖沿槳偏移中位 %（負＝畫短）｜內縮>5% 張數｜信心中位"); g = collections.defaultdict(list); [g[grp(s)].append(s) for s in G]
for n, S in g.items():
    o = []
    for m in M:
        d = [((P[m][s][0] - G[s])[2:] @ (G[s][2:] - G[s][:2])) / ((G[s][2:] - G[s][:2]) @ (G[s][2:] - G[s][:2])) * 100 for s in S if s in P[m]]; o.append(f"{m} {np.median(d):+.1f}/{sum(x < -5 for x in d)}/{np.median([P[m][s][1] for s in S if s in P[m]]):.2f}")
    print(n, len(S), " | ".join(o))
def l27(f, m): return np.array([[float(r[c] or "nan") for c in ("p1x", "p1y", "p2x", "p2y")] for r in csv.DictReader(open(f"report/finetune/{f}.csv")) if r["model"] == m])
a, b, h = l27("L027_cs_s2", "cs_s2e9"), l27("L027_cs_s3", "cs_s3e9"), l27("L027_ft", "hb_s3"); ln = lambda q: np.hypot(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
for x, y in ((0, 570), (570, 900), (900, 1202)): print("L027", x, y, "cs_s2/cs_s3 長度比 中位 %.3f p5 %.3f" % (np.nanmedian((ln(a) / ln(b))[x:y]), np.nanpercentile((ln(a) / ln(b))[x:y], 5)), "cs_s3/hb_s3 %.3f" % np.nanmedian((ln(b) / ln(h))[x:y]))
T = []
import glob
for s in ("L005_000003", "L005_000029", "L005_000044", "L051_000024"):
    im = cv2.imread(glob.glob(f"data/ft_short/exampack/val960/*__{s}.webp")[0])[..., 1]; h_, w_ = im.shape; q = G[s] / W * np.array([w_, h_] * 2); c = q[2:] * .75 + q[:2] * .25; r = 60; x0, y0 = int(np.clip(c[0] - r, 0, w_ - 2 * r)), int(np.clip(c[1] - r, 0, h_ - 2 * r)); z = cv2.cvtColor(cv2.resize(im[y0:y0 + 2 * r, x0:x0 + 2 * r], (480, 480), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR); k = z.copy()
    for p, col in ((q, (0, 255, 0)), (P["hb_s2"][s][0] / W * np.array([w_, h_] * 2), (255, 128, 0)), (P["cs_s2e9"][s][0] / W * np.array([w_, h_] * 2), (0, 0, 255)), (P["cs_s3e9"][s][0] / W * np.array([w_, h_] * 2), (0, 255, 255))): cv2.circle(k, tuple(int(v) for v in (p[2:] - [x0, y0]) * 4), 8, col, 2, cv2.LINE_AA)
    cv2.putText(k, s, (6, 20), 0, .6, (0, 255, 255), 2); T.append(np.vstack([z, k]))
cv2.imwrite("report/finetune/seed2.jpg", np.hstack(T), [1, 92])
