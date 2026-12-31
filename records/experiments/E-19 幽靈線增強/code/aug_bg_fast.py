"""（快版：只算受影響的範圍，輸出和 aug_bg.py 相同，見 test_fast.py）背景干擾增強：條紋、黑色塊狀物（螢幕、器材）與局部變暗，畫在槳與會動的東西後面。import 後呼叫 install()，掛在 Ultralytics 的 Albumentations 之前（mosaic、縮放平移之後）。
輸入是三幀灰階 [t-1, t, t+1]，標註屬於中間通道 t。背景是靜止的，所以三個通道畫同樣的條紋；會動的部分用三幀差找出來保留。"""
import random
import cv2, numpy as np
P_STRIPE, P_SLAB, P_DARK = 0.25, 0.30, 0.20


def _motion(f8, dil=True):  # 三通道各自「在動」的程度；中位數用 min/max 算，和 np.median 結果相同
    a, b, c = (np.ascontiguousarray(f8[..., i]) for i in range(3)); med = cv2.max(cv2.min(a, b), cv2.min(cv2.max(a, b), c)); out = []
    for x in (a, b, c):
        m = np.clip((cv2.GaussianBlur(cv2.absdiff(x, med).astype(np.float32), (0, 0), 1.0) - 8) / 14, 0, 1); out.append(cv2.dilate(m, np.ones((3, 3), np.uint8)) if dil else m)
    return out


def _roi(pts, pad, h, w):
    x0, y0 = np.floor(np.min(pts, 0)).astype(int) - pad; x1, y1 = np.ceil(np.max(pts, 0)).astype(int) + pad
    return max(0, x0), max(0, y0), min(w, x1 + 1), min(h, y1 + 1)


def keep(im, k, box):  # box 範圍內每個通道要保留（不被條紋蓋住）的遮罩；呼叫端的 box 已含模糊需要的邊
    h, w = im.shape[:2]; L = max(8.0, float(np.hypot(*(k[0] - k[1])))); x0, y0, x1, y1 = box; P = 16
    X0, Y0, X1, Y1 = max(0, x0 - P), max(0, y0 - P), min(w, x1 + P), min(h, y1 + P); cap = np.zeros((h, w), np.float32)
    cv2.line(cap, tuple(int(v) for v in k[0]), tuple(int(v) for v in k[1]), 1.0, max(3, int(L * 0.045)), cv2.LINE_AA); cap = cap[Y0:Y1, X0:X1]
    out = _motion(im[Y0:Y1, X0:X1])
    still = max(float(o[8:-8, 8:-8].sum()) for o in out) / (h * w) < 0.0021 and max(o.mean() for o in _motion(im)) < 0.002  # 小範圍已超過門檻就不用算全圖
    for c in range(3): out[c] = np.maximum(out[c], cap) if c == 1 or still else out[c]
    return cv2.GaussianBlur(np.dstack(out), (0, 0), 0.8)[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0]


def _paste(im, k, N, M, s, pts):  # 只算貼上去的範圍，其他像素不動
    h, w = im.shape[:2]; x0, y0, x1, y1 = b = _roi(pts, 16, h, w)
    if x1 <= x0 or y1 <= y0: return im
    q = 16; X0, Y0, X1, Y1 = max(0, x0 - q), max(0, y0 - q), min(w, x1 + q), min(h, y1 + q); cut = (slice(y0 - Y0, y1 - Y0), slice(x0 - X0, x1 - X0))
    n, m = (cv2.GaussianBlur(z[Y0:Y1, X0:X1], (0, 0), s)[cut] for z in (N, M)); a = keep(im, k, b); r = im[y0:y1, x0:x1]; z = m[..., None] * (1 - a)
    im = im.copy(); im[y0:y1, x0:x1] = np.clip(r * (1 - z) + (n / np.maximum(m, 1e-3))[..., None] * z, 0, 255).astype(np.uint8); return im


def stripes(im, k, rng=random):
    L = max(8.0, float(np.hypot(*(k[0] - k[1])))); h, w = im.shape[:2]; r = rng.random(); pts = []
    base = k[1] if r < .6 else (k[0] + k[1]) / 2 if r < .8 else np.array([rng.uniform(0, w), rng.uniform(0, h)]); c = base + np.array([rng.gauss(0, .15), rng.gauss(0, .08)]) * L
    ang = np.radians(rng.gauss(0, 5) if rng.random() < .7 else rng.uniform(0, 180)); u, v = np.array([np.cos(ang), np.sin(ang)]), np.array([-np.sin(ang), np.cos(ang)])
    n = rng.choice([1, 2, 3, 3, 4, 5]); t = rng.uniform(.018, .05) * L; g = t * rng.uniform(.6, 1.6); l = rng.uniform(.35, 1.2) * L; dark = rng.uniform(8, 80); lit = rng.uniform(150, 235) if rng.random() < .6 else None
    N, M = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32); box = lambda o, e: np.array([o - u * l / 2 - v * e / 2, o + u * l / 2 - v * e / 2, o + u * l / 2 + v * e / 2, o - u * l / 2 + v * e / 2])
    if lit and n > 1: pts.append(box(c, n * t + (n + 1) * g)); q = np.int32(pts[-1] * 16); cv2.fillPoly(N, [q], lit, cv2.LINE_AA, 4); cv2.fillPoly(M, [q], 1.0, cv2.LINE_AA, 4)
    for i in range(n): pts.append(box(c + v * (i - (n - 1) / 2) * (t + g), t)); q = np.int32(pts[-1] * 16); cv2.fillPoly(N, [q], dark, cv2.LINE_AA, 4); cv2.fillPoly(M, [q], 1.0, cv2.LINE_AA, 4)
    s = rng.uniform(.4, 1.1); return _paste(im, k, N, M, s, np.concatenate(pts))


def slabs(im, k, rng=random):  # 黑色直立塊狀物：像 L005 槳後面的黑螢幕，多半在槳的下半段後面
    L = max(8.0, float(np.hypot(*(k[0] - k[1])))); h, w = im.shape[:2]; pts = []; N, M = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    for _ in range(rng.choice([1, 1, 2, 3])):
        c = k[0] + (k[1] - k[0]) * rng.uniform(.35, 1.05) + np.array([rng.gauss(0, .10), rng.gauss(0, .08)]) * L; W, H = rng.uniform(.05, .28) * L, rng.uniform(.25, .7) * L; g = np.radians(rng.gauss(0, 6)); u, v = np.array([np.cos(g), np.sin(g)]), np.array([-np.sin(g), np.cos(g)]); d = rng.uniform(5, 55)
        q = lambda s: np.int32([(c + (x * W * s + rng.gauss(0, .01) * L) * u / 2 + y * H * s * v / 2) * 16 for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]); b = q(1); pts.append(b / 16); cv2.fillPoly(N, [b], d, cv2.LINE_AA, 4); cv2.fillPoly(M, [b], 1.0, cv2.LINE_AA, 4)
        if rng.random() < .4: e = q(rng.uniform(.7, .92)); pts.append(e / 16); cv2.fillPoly(N, [e], rng.uniform(20, 160), cv2.LINE_AA, 4)  # 有些是亮著的螢幕
    s = rng.uniform(.4, 1.1); return _paste(im, k, N, M, s, np.concatenate(pts))


def darken(im, k, rng=random):  # 局部陰影：連槳一起變暗
    h, w = im.shape[:2]; L = max(8.0, float(np.hypot(*(k[0] - k[1])))); c = k[0] + (k[1] - k[0]) * rng.uniform(0, 1) + np.array([rng.gauss(0, .15), rng.gauss(0, .15)]) * L
    m = np.zeros((h, w), np.float32); n = rng.randint(4, 7); th = np.sort([rng.uniform(0, 2 * np.pi) for _ in range(n)]); R = [rng.uniform(.25, .7) * L for _ in range(n)]
    p = np.int32([[c[0] + r * np.cos(x), c[1] + r * np.sin(x)] for r, x in zip(R, th)]); cv2.fillPoly(m, [p], 1.0); sg = max(1, rng.uniform(.05, .14) * L); f = 1 - rng.uniform(.25, .7)
    x0, y0, x1, y1 = _roi(p, int(4 * sg) + 3, h, w)
    if x1 <= x0 or y1 <= y0: return im
    q = int(4 * sg) + 3; X0, Y0, X1, Y1 = max(0, x0 - q), max(0, y0 - q), min(w, x1 + q), min(h, y1 + q); b = cv2.GaussianBlur(m[Y0:Y1, X0:X1], (0, 0), sg)[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0]
    im = im.copy(); im[y0:y1, x0:x1] = (im[y0:y1, x0:x1] * (1 - b * f)[..., None]).astype(np.uint8); return im


def apply(im, K, rng=random):
    for k in K:
        if rng.random() < P_STRIPE: im = stripes(im, k, rng)
        if rng.random() < P_SLAB: im = slabs(im, k, rng)
        if rng.random() < P_DARK: im = darken(im, k, rng)
    return im


def install():
    from ultralytics.data import augment as U
    old = U.Albumentations.__call__
    def call(self, labels):
        I = labels["instances"]; K = I.keypoints
        if K is not None: K = K[np.asarray(labels["cls"]).ravel() == 0]   # 只看槳（類別 0）；骨架那類的前兩點是空的
        if K is not None and len(K):
            h, w = labels["img"].shape[:2]; K = K[..., :2] * ((w, h) if I.normalized else 1); labels["img"] = np.ascontiguousarray(apply(labels["img"], K.astype(np.float32)))
        return old(self, labels)
    U.Albumentations.__call__ = call
