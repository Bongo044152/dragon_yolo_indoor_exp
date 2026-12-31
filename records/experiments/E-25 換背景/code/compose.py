"""換背景第 3 步：合成。三幀用同一張新背景，標註不變。
  新圖 = 原圖 + (1 - a) * (新背景 - 舊背景)，a 是前景不透明度；快划的槳是半透明的，所以 a 要用舊背景反推。
用法: python compose.py 原料目錄 輸出目錄 背景清單(逗號分隔) [起號 迄號]   輸出 <代號>_<t>_{0,1,2}.jpg（換好背景的三幀）"""
import csv, os, sys
import cv2, numpy as np
cv2.setNumThreads(1); I, O, BG = sys.argv[1], sys.argv[2], sys.argv[3].split(","); M = list(csv.DictReader(open(I + "/meta.csv"))); lo, hi = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (0, len(M))
F = np.array([42, 40, 40], np.float32)                       # 槳身顏色（BGR，深灰）
def cover(im, w, h):
    s = max(w / im.shape[1], h / im.shape[0]); im = cv2.resize(im, (int(im.shape[1] * s + 1), int(im.shape[0] * s + 1)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR); y, x = (im.shape[0] - h) // 2, (im.shape[1] - w) // 2; return im[y:y + h, x:x + w].astype(np.float32)
def clean(v, masks):                                          # 舊背景：把「人一直都在」的地方補起來
    p = cv2.imread(f"{I}/plate_{v}.png"); h, w = p.shape[:2]; u = np.zeros((h, w), np.uint8)
    for m in masks: u |= m
    u = cv2.dilate(u, np.ones((25, 25), np.uint8)); s = cv2.inpaint(cv2.resize(p, (w // 4, h // 4), interpolation=cv2.INTER_AREA), cv2.resize(u, (w // 4, h // 4), interpolation=cv2.INTER_NEAREST), 5, cv2.INPAINT_TELEA); s = cv2.resize(s, (w, h)); k = cv2.GaussianBlur(u, (0, 0), 4).astype(np.float32)[..., None] / 255; return p * (1 - k) + s * k
def paddle(C, B, q, person):
    """沿槳身一段一段估橫向的不透明度剖面，再貼回去。範圍超出標註槳尖 9%，那一段只信影像，槳實際多長就剪多長。"""
    h, w = C.shape[:2]; a, b = q[:2], q[2:]; L = np.hypot(*(b - a)); d = (b - a) / L; n = np.array([-d[1], d[0]])
    y, x = np.mgrid[0:h, 0:w].astype(np.float32); s = ((x - a[0]) * d[0] + (y - a[1]) * d[1]) / L; o = (x - a[0]) * n[0] + (y - a[1]) * n[1]
    R, NS, S0, SP = int(.075 * L), 42, -.04, 1.14
    Z = (s > S0) & (s < S0 + SP) & (np.abs(o) < R)
    D = F - B; e = (D * D).sum(-1); al = np.clip(((C - B) * D).sum(-1) / np.maximum(e, 1), 0, 1); W = np.clip(e / 20000, 0, 1) * (~person) * (e > 3000)
    al[(s > 1) & (np.abs(C - B - al[..., None] * D).max(-1) > 25)] = 0      # 槳尖以外：顏色不像「槳＋舊背景」的混合就不是槳
    si = np.clip(((s[Z] - S0) / SP * NS).astype(int), 0, NS - 1); oi = (o[Z] + R).astype(int); num = np.zeros((NS, 2 * R + 1), np.float32); den = num.copy(); np.add.at(num, (si, oi), (al * W)[Z]); np.add.at(den, (si, oi), W[Z])
    num, den = (cv2.GaussianBlur(z, (0, 0), sigmaX=.8, sigmaY=1.2) for z in (num, den))
    g = np.exp(-.5 * (np.arange(-R, R + 1) / (.012 * L)) ** 4); body = (np.arange(NS) + .5) / NS * SP + S0 < 1; P = (num + .4 * g * body[:, None]) / (den + .4); P[P < .12] = 0
    c = np.arange(-R, R + 1)
    for r in P:                                               # 只留和槳身相連的那一團；中間的反光（看起來像半透明）填滿
        i = j = int(np.argmax(np.where(np.abs(c) < .035 * L, r, 0)))
        while i > 0 and r[i - 1] > .1: i -= 1
        while j < 2 * R and r[j + 1] > .1: j += 1
        r[:i] = 0; r[j + 1:] = 0; r[:] = np.minimum(np.maximum.accumulate(r), np.maximum.accumulate(r[::-1])[::-1])
    m = cv2.remap(P.astype(np.float32), (o + R).astype(np.float32), ((s - S0) / SP * NS - .5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.where(Z, m * np.clip((s - S0) / .02, 0, 1), 0).astype(np.float32)
def flywheel(mac):
    """風扇輪上緣靠內側的點：繩子大致往那裡去。輪子在遮罩比較高大的那一端。"""
    X = np.nonzero(mac.any(0))[0]; k = (X[-1] - X[0]) // 5; l, r = mac[:, X[0]:X[0] + k] > 0, mac[:, X[-1] - k:X[-1]] > 0; left = l.sum() > r.sum(); y = np.nonzero((l if left else r).any(1))[0]
    return np.array([X[0] + k if left else X[-1] - k, y[0] + 20], np.float32)
def rope(C, B, q, wheel, off):
    """槳尖到風扇輪的繩子：每一小段找最不像舊背景的位置，擬合一條平滑曲線，整條照曲線畫。看不清楚（對得上的不到四成）就不畫。"""
    h, w = C.shape[:2]; b = q[2:]; d = wheel - b; L = np.hypot(*d); d = d / L; n = np.array([-d[1], d[0]]); H = int(.12 * L); ss, oo = np.linspace(.01, .97, 160), np.arange(-H, H + 1)
    mx = (b[0] + ss[:, None] * L * d[0] + oo * n[0]).astype(np.float32); my = (b[1] + ss[:, None] * L * d[1] + oo * n[1]).astype(np.float32); e = cv2.remap(cv2.GaussianBlur(np.abs(C - B).max(-1), (0, 0), 1), mx, my, cv2.INTER_LINEAR); hide = cv2.remap(off.astype(np.float32), mx, my, cv2.INTER_LINEAR) > .3
    e[hide] = 0; e[np.abs(oo)[None].repeat(160, 0) > 6 + H * np.sin(np.pi * ss)[:, None] ** .7] = 0; k = e.argmax(1); v = e.max(1); K = v > 16; out = np.zeros((h, w), np.float32)
    if K.sum() < 20: return out
    best = (0, None); rng = np.random.default_rng(0); I = np.flatnonzero(K)
    for _ in range(150):
        j = rng.choice(I, 3, replace=False); f = np.polyfit(ss[j], oo[k[j]], 2); c = np.sum(np.abs(np.polyval(f, ss[I]) - oo[k[I]]) < 3)
        if c > best[0]: best = (c, f)
    if best[0] < .4 * (~hide.all(1)).sum() or best[0] < 20: return out
    G = I[np.abs(np.polyval(best[1], ss[I]) - oo[k[I]]) < 3]; f = np.polyfit(ss[G], oo[k[G]], 3 if len(G) > 40 else 2); O = np.polyval(f, ss); pt = np.stack([b[0] + ss * L * d[0] + O * n[0], b[1] + ss * L * d[1] + O * n[1]], 1)
    cv2.polylines(out, [np.round(pt * 16).astype(np.int32)], False, 1., 3, cv2.LINE_8, 4); a = np.clip((np.abs(C - B).max(-1) - 8) / 22, .35, 1); return cv2.GaussianBlur(out, (0, 0), .7) * a * ~off
def one(i, r):
    v, t = r["vid"], int(r["t"]); z = np.load(f"report/auto/res/{v}.npz"); T = z["t"].astype(int); j = int(np.flatnonzero(T == t)[0]); Q = z["q"].astype(np.float32); q1 = np.array([float(r[c]) for c in ("x1", "y1", "x2", "y2")], np.float32); q3 = [(Q[j - 1] + q1) / 2, q1, (q1 + Q[j + 1]) / 2] if T[j + 1] - t == 2 else [Q[j - 1], q1, Q[j + 1]]
    b = f"{I}/{v}_{t:06d}_"; Cs = [cv2.imread(f"{b}{k}.jpg").astype(np.float32) for k in range(3)]; h, w = Cs[0].shape[:2]; ps = [cv2.imread(f"{b}{k}_person.png", 0) for k in range(3)]; allp = [cv2.imread(f"{I}/{x['vid']}_{int(x['t']):06d}_1_person.png", 0) for x in M if x["vid"] == v]; B = clean(v, allp + ps); mac = cv2.imread(f"{I}/mach_{v}.png", 0); N = cover(cv2.imread(BG[i % len(BG)]), w, h)
    wheel = flywheel(mac); mf = cv2.GaussianBlur(cv2.erode(mac, np.ones((3, 3), np.uint8)), (0, 0), 1.2).astype(np.float32) / 255; lum = np.clip((N.mean() / 125) ** .35, .8, 1.15); out = []
    for k in range(3):
        C = Cs[k]; pm = ps[k] > 127; pf = cv2.GaussianBlur(cv2.erode(ps[k], np.ones((5, 5), np.uint8)), (0, 0), 1.6).astype(np.float32) / 255; pa = paddle(C, B, q3[k], cv2.dilate(ps[k], np.ones((9, 9), np.uint8)) > 0); ro = rope(C, B, q3[k], wheel, pm | (mac > 0)); hard = np.maximum(pf, mf); soft = np.maximum(pa, ro)
        S = np.clip(C - (1 - soft[..., None]) * B, 0, soft[..., None] * 255)                     # 前景自己的光（預乘 a）
        fg = S + (1 - soft[..., None]) * N / lum; new = C * hard[..., None] + fg * (1 - hard[..., None]); new = np.where((np.maximum(hard, soft) > .02)[..., None], new, N / lum) * lum; out.append(new)
        cv2.imwrite(f"{O}/{v}_{t:06d}_{k}.jpg", np.clip(new, 0, 255).astype(np.uint8), [1, 95])
    return f"{v} {t}"
for i in range(lo, min(hi, len(M))): print(one(i, M[i]), flush=True)
