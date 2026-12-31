"""L005 回槳畫短的原因：同一張真實圖只改一件事。noring＝只把白環塗深；noglare＝只把手以下反光的槳身塗深，白環留著；nobth＝反光和白環都塗深；wall＝槳尖附近的背景換成平的牆色，槳不動。
前後幀的槳位置用 v1.2.5 軌跡的方向，長度用標註。用法: python l005_cause.py make|score"""
import csv, glob, os, sys, cv2, numpy as np
D = "data/extra_L005r"; O = "data/ft_short/l005cause"; A = np.array([960, 540] * 2); S = sorted(os.path.basename(f)[:-5] for f in glob.glob(D + "/images/val/*.webp")); G = {}
for s in S: v = [float(x) for x in open(f"{D}/labels/val/{s}.txt").read().split()]; G[s] = np.array([v[5], v[6], v[8], v[9]]) * A
KS = ("orig", "noring", "noglare", "nobth", "wall")
if sys.argv[1] == "make":
    T = [r for r in csv.DictReader(open("analysis/out/v125/L005_track.csv")) if r["p1x"]]; fr = np.array([int(r["frame"]) for r in T]); at = lambda t: np.array([np.interp(t, fr, [float(r[k]) for r in T]) for k in ("p1x", "p1y", "p2x", "p2y")]); os.makedirs(O, exist_ok=True); prev = []
    def pos(s, d):
        g = G[s]; t = int(s[-6:]); n = f"L005_{t + d:06d}"
        if d == 0: return g
        if n in G: return G[n]
        a, b = at(t + d), at(t); ang = lambda q: np.arctan2(q[3] - q[1], q[2] - q[0]); da = ang(a) - ang(b); u = g[2:] - g[:2]; R = np.array([[np.cos(da), -np.sin(da)], [np.sin(da), np.cos(da)]]); p = g[:2] + (a[:2] - b[:2]) * K; return np.r_[p, p + R @ u]
    K = 960 / 3840; n = 0
    for s in S:
        im = cv2.resize(cv2.imread(f"{D}/images/val/{s}.webp"), (960, 540), interpolation=cv2.INTER_AREA); Q = [pos(s, d) for d in (-1, 0, 1)]
        if any(q is None for q in Q): continue
        n += 1; V = {k: [] for k in KS}
        for j in range(3):
            g = im[..., j].astype(np.float32); q = Q[j]; e = q[2:]; u = q[:2] - e; L = np.hypot(*u); u = u / L; m = np.array([-u[1], u[0]]); y, x = np.mgrid[0:540, 0:960].astype(np.float32); al = ((x - e[0]) * u[0] + (y - e[1]) * u[1]) / L; ac = ((x - e[0]) * m[0] + (y - e[1]) * m[1]) / L
            sig = lambda z: 1 / (1 + np.exp(np.clip(z, -30, 30))); prof = sig((abs(ac) - .017) * L / .8); inside = sig((abs(ac) - .035) * L / 1.2) * sig((-al - .02) * L / 1.2); seg = sig((.05 - al) * L / 1.5) * sig((al - .32) * L / 1.5)
            cen = np.array([g[(abs(ac) < .006) & (abs(al - z) < .012)].mean() for z in np.linspace(.10, .26, 33)]); rs = np.linspace(.10, .26, 33)[int(np.argmax(np.convolve(cen, np.ones(5) / 5, "same")[2:-2])) + 2]; dark = float(np.percentile(g[(abs(ac) < .010) & (al > .6) & (al < .9)], 25)); ring = sig((abs(al - rs) - .042) * L / 1.2); tube = sig((.015 - al) * L / 1.2) * sig((al - .35) * L / 1.5)
            f = lambda z, w: z * (1 - prof * w) + np.minimum(z, dark) * prof * w
            reg = sig((np.hypot((al - .1) * L, ac * L) - .33 * L) / 4) * (1 - inside) * sig((al - .38) * L / 3); wl = lambda z: z * (1 - reg) + 185 * reg
            [V[k].append(np.clip(h, 0, 255).round().astype(np.uint8)) for k, h in (("orig", g), ("noring", f(g, tube * ring)), ("noglare", f(g, tube * (1 - ring))), ("nobth", f(g, tube)), ("wall", wl(g)))]
        for k in KS: cv2.imwrite(f"{O}/{k}__{s}.webp", cv2.merge(V[k]), [cv2.IMWRITE_WEBP_QUALITY, 95])
        if s[-6:] in ("000643", "000796", "001105", "001401", "001684", "001810"): c = q[:2] * .35 + q[2:] * .65; x0, y0 = int(np.clip(c[0] - 110, 0, 740)), int(np.clip(c[1] - 110, 0, 320)); t = np.hstack([cv2.resize(V[k][1][y0:y0 + 220, x0:x0 + 220], (260, 260), interpolation=cv2.INTER_CUBIC) for k in KS]); cv2.putText(t, s, (6, 20), 0, .6, 255, 2); prev.append(t)
    print(n, "張"); cv2.imwrite("report/finetune/l005_cause.jpg", np.vstack([np.hstack(prev[i:i + 2]) for i in range(0, len(prev) - 1, 2)]), [1, 92])
else:
    P = {(r["model"], r["set"], r["stem"]): np.array([float(r[k]) for k in ("x1", "y1", "x2", "y2")]) * A if r["x1"] else None for r in csv.DictReader(open("report/finetune/l005_cause.csv"))}
    for m in dict.fromkeys(k[0] for k in P):
        for z in KS:
            a = [(P[k], G[k[2]]) for k in P if k[0] == m and k[1] == z]; d = np.array([100 * (p[2:] - g[2:]) @ (g[:2] - g[2:]) / ((g[:2] - g[2:]) @ (g[:2] - g[2:])) for p, g in a if p is not None]); e = np.array([100 * max(np.hypot(*(p - g)[:2]), np.hypot(*(p - g)[2:])) / np.hypot(*(g[2:] - g[:2])) for p, g in a if p is not None]); print(m.ljust(7), z.ljust(7), len(a), "漏", sum(p is None for p, _ in a), ">10%:", (e > 10).sum(), "內縮>5%:", (d > 5).sum(), f"內縮中位 {np.median(d):.2f} p95 {np.percentile(d, 95):.1f}")
