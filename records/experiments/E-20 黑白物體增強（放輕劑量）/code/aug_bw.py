"""黑白物體增強（輕量版）：P 的槳會加一種，方塊畫在槳與會動的東西後面（黑 55%、白 15%、花紋 30%），或局部變暗／變亮（連槳一起）。
加完兩端對比不夠就換一次，再不行就不加。幾乎不動的畫面不畫方塊（分不出手和背景，會蓋到手），只做局部明暗。掛在拼圖、縮放之後。"""
import os, random, sys
import cv2, numpy as np
D = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D, D + "/../train_static"]
from aug_bg import keep
P = .25; COUNT = {"n": 0, "加": 0, "放棄": 0}


def ends(im, k, L):                          # 兩端：槳身和兩側背景的亮度差（中間通道）
    g = im[..., 1].astype(np.float32); u = (k[1] - k[0]) / L; n = np.array([-u[1], u[0]]); out = []
    for e, s in ((k[0], 1), (k[1], -1)):
        a = e + np.linspace(.02, .12, 6)[:, None] * L * s * u; f = lambda p: cv2.remap(g, p[:, :1].astype(np.float32), p[:, 1:].astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).mean(); c = f(a); out.append(max(abs(c - f(a + n * .05 * L)), abs(c - f(a - n * .05 * L))))
    return out


def block(im, k, a, L, rng):
    h, w = im.shape[:2]; c = k[0] + (k[1] - k[0]) * (rng.uniform(.6, 1.02) if rng.random() < .75 else rng.uniform(-.02, .4)) + np.array([rng.gauss(0, .06), rng.gauss(0, .06)]) * L; W, H, g = rng.uniform(.2, .7) * L, rng.uniform(.25, .65) * L, rng.gauss(0, .05); R = int(np.hypot(W, H) / 2 + 4)
    x0, x1, y0, y1 = max(int(c[0]) - R, 0), min(int(c[0]) + R, w), max(int(c[1]) - R, 0), min(int(c[1]) + R, h)
    if x1 - x0 < 4 or y1 - y0 < 4: return im
    y, x = np.mgrid[y0:y1, x0:x1].astype(np.float32); u = (x - c[0]) * np.cos(g) + (y - c[1]) * np.sin(g); v = -(x - c[0]) * np.sin(g) + (y - c[1]) * np.cos(g); lo, hi = rng.uniform(8, 45), rng.uniform(185, 240); r = rng.random()
    if r < .55: T = np.full(x.shape, lo, np.float32)
    elif r < .70: T = np.full(x.shape, hi, np.float32)
    else:
        q = 2 * np.pi / max(rng.uniform(.07, .16) * L, 4); p = rng.uniform(0, 6.28); z = rng.choice((np.sin(q * u + p), np.sin(q * v + p), np.sin(q * u + p) * np.sin(q * v), np.sin(q * (u - v) * .7 + p), np.sin(q * (u + .5 * v) + 1.5 * np.sin(q * .3 * v + p)))); T = lo + (hi - lo) * (z > 0).astype(np.float32)
    s = rng.uniform(.5, 1.1); M = cv2.GaussianBlur(((abs(u) < W / 2) & (abs(v) < H / 2)).astype(np.float32), (0, 0), s); T = cv2.GaussianBlur(T, (0, 0), s); z = M[..., None] * (1 - a[y0:y1, x0:x1]); out = im.copy(); out[y0:y1, x0:x1] = np.clip(im[y0:y1, x0:x1] * (1 - z) + T[..., None] * z, 0, 255); return out


def light(im, k, L, rng):
    h, w = im.shape[:2]; m = np.zeros((h, w), np.float32); r = rng.random(); C = [(k[0] + k[1]) / 2] if r < .4 else [k[1]] if r < .7 else [k[0]] if r < .85 else [k[0], k[1]]; big = .55 if r < .4 else .25
    for c in C: n = 8; th = (np.arange(n) + np.array([rng.uniform(-.25, .25) for _ in range(n)])) * 2 * np.pi / n; q = np.array([rng.uniform(.8, 1.2) for _ in range(n)]) * big * L; cv2.fillPoly(m, [np.int32(c + np.array([rng.gauss(0, .05), rng.gauss(0, .05)]) * L + np.c_[q * np.cos(th), q * np.sin(th)])], 1.)
    m = cv2.GaussianBlur(m, (0, 0), max(1, .05 * L))[..., None]
    if rng.random() < .5: return np.clip(im * (1 - m * rng.uniform(.5, .8)), 0, 255).astype(np.uint8)
    b = rng.uniform(.4, .7); return np.clip(im * (1 - m * b) + 255 * m * b, 0, 255).astype(np.uint8)


def apply(im, K, rng=random, p=None):
    h, w = im.shape[:2]
    for k in K:
        L = float(np.hypot(*(k[1] - k[0]))); COUNT["n"] += 1
        if L < 25 or not all(0 <= q[0] < w and 0 <= q[1] < h for q in k) or rng.random() >= (P if p is None else p): continue
        R = int(1.3 * L); c = (k[0] + k[1]) / 2; x0, x1, y0, y1 = max(int(c[0]) - R, 0), min(int(c[0]) + R, w), max(int(c[1]) - R, 0), min(int(c[1]) + R, h); S = im[y0:y1, x0:x1]; q = (k - [x0, y0]).astype(np.float32); f = S.astype(np.int16); still = (f.max(2) - f.min(2) > 12).mean() < .01; e0 = ends(S, q, L); a = None
        for _ in range(2):
            if still or rng.random() < .35: o = light(S, q, L, rng)
            else: a = keep(S, q)[0] if a is None else a; o = block(S, q, a, L, rng)
            if all(y >= min(12, .6 * x) for x, y in zip(e0, ends(o, q, L))): im = im.copy(); im[y0:y1, x0:x1] = o; COUNT["加"] += 1; break
        else: COUNT["放棄"] += 1
    return im


def install():
    from ultralytics.data import augment as U
    old = U.Albumentations.__call__
    def call(self, labels):
        I = labels["instances"]; K = I.keypoints
        if K is not None and len(K): h, w = labels["img"].shape[:2]; labels["img"] = np.ascontiguousarray(apply(labels["img"], (K[..., :2] * ((w, h) if I.normalized else 1)).astype(np.float32)))
        if COUNT["n"] >= 3000 and not COUNT.get("印"): COUNT["印"] = 1; print("\nBW", COUNT, flush=True)
        return old(self, labels)
    U.Albumentations.__call__ = call


if __name__ == "__main__":                   # 樣張：python aug_bw.py 圖目錄 輸出.jpg
    import glob, time; F = sorted(glob.glob(sys.argv[1] + "/*.jpg")); rng = random.Random(3); T = []; t = 0
    for f in rng.sample(F, 24):
        im = cv2.imread(f); h, w = im.shape[:2]; a = [float(x) for x in open(f.replace("/images/", "/labels/")[:-3] + "txt").read().split()]; k = np.array([[a[5] * w, a[6] * h], [a[8] * w, a[9] * h]], np.float32); s = time.time(); o = apply(im, [k], rng, 1.); t += time.time() - s; L = np.hypot(*(k[1] - k[0])); r = int(min(max(.8 * L, 70), 269)); c = k.mean(0); x0, y0 = int(np.clip(c[0] - r, 0, w - 2 * r)), int(np.clip(c[1] - r, 0, h - 2 * r))
        T.append(np.hstack([cv2.resize(z[y0:y0 + 2 * r, x0:x0 + 2 * r, 1], (240, 240)) for z in (im, o)] + [np.full((240, 6), 255, np.uint8)]))
    cv2.imwrite(sys.argv[2], np.vstack([np.hstack(T[i:i + 4]) for i in range(0, 24, 4)]), [1, 90]); print(COUNT, "每張 %.1f ms" % (1000 * t / 24))
