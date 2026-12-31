"""驗證白環假設：同一張圖畫環前後成對推論。make＝做考題（240 張 × 原圖／白環）；score＝看槳尖有沒有往內縮、是不是停在環上。用法: python ring_test.py make|score"""
import csv, glob, os, sys, cv2, numpy as np
O = "data/ft_short/ringtest"; B = sorted(glob.glob("data/ft_short/up3/images/train/b_*.jpg")); B = [B[int(i)] for i in np.linspace(0, len(B) - 1, 240)]; S = [os.path.basename(f)[2:-4] for f in B]
if sys.argv[1] == "make":
    os.makedirs(O, exist_ok=True)
    for f, s in zip(B, S): [cv2.imwrite(f"{O}/{k}__{s}.webp", cv2.imread(p), [cv2.IMWRITE_WEBP_QUALITY, 95]) for k, p in (("orig", f"data/ft_short/up2/images/train/f_{s}.jpg"), ("ring", f))]
    print(len(os.listdir(O)))
else:
    G = {}; c = lambda s: float(np.random.default_rng([sum(map(ord, s.rsplit("_", 1)[0])), int(s.rsplit("_", 1)[1])]).uniform(.08, .25)); A = np.array([960, 540] * 2)
    for s in S: v = [float(x) for x in open(f"data/ft_short/up3/labels/train/b_{s}.txt").read().split()]; G[s] = np.array([v[5], v[6], v[8], v[9]]) * A
    P = {(r["model"], r["set"], r["stem"]): np.array([float(r[k]) for k in ("x1", "y1", "x2", "y2")]) * A if r["x1"] else None for r in csv.DictReader(open("report/finetune/ring.csv"))}
    for m in dict.fromkeys(k[0] for k in P):
        for z in ("orig", "ring"):
            d, st, miss, bad = [], 0, 0, 0
            for s in S:
                p, g = P[m, z, s], G[s]
                if p is None: miss += 1; continue
                u = g[:2] - g[2:]; L = np.hypot(*u); x = float((p[2:] - g[2:]) @ u / L / L); e = max(np.hypot(*(p - g)[:2]), np.hypot(*(p - g)[2:])) / L; d.append(100 * x); bad += e > .1; st += x > .05 and abs(x - c(s)) < .04
            print(m.ljust(7), z, "漏", miss, ">10%:", bad, "槳尖內縮 中位%.2f p95 %.1f 最大%.1f" % (np.median(d), np.percentile(d, 95), max(d)), "內縮>5%:", int((np.array(d) > 5).sum()), "停在環上:", st)
