"""背景干擾增強：條紋、黑色塊狀物（螢幕、器材）與局部變暗，畫在槳與會動的東西後面。import 後呼叫 install()，掛在 Ultralytics 的 Albumentations 之前（mosaic、縮放平移之後）。
輸入是三幀灰階 [t-1, t, t+1]，標註屬於中間通道 t。背景是靜止的，所以三個通道畫同樣的條紋；會動的部分用三幀差找出來保留。"""
import random
import cv2, numpy as np
P_STRIPE, P_SLAB, P_DARK = 0.25, 0.30, 0.20


def keep(im, k):  # 每個通道要保留（不被條紋蓋住）的遮罩
    h, w = im.shape[:2]; f = im.astype(np.float32); med = np.median(f, axis=2); L = max(8.0, float(np.hypot(*(k[0] - k[1])))); cap = np.zeros((h, w), np.float32)
    cv2.line(cap, tuple(int(v) for v in k[0]), tuple(int(v) for v in k[1]), 1.0, max(3, int(L * 0.045)), cv2.LINE_AA)
    out = []
    for c in range(3):
        m = np.clip((cv2.GaussianBlur(np.abs(f[..., c] - med), (0, 0), 1.0) - 8) / 14, 0, 1); m = cv2.dilate(m, np.ones((3, 3), np.uint8))
        out.append(m)
    still = max(o.mean() for o in out) < 0.002  # 幾乎沒動：槳在三個通道同一處
    for c in range(3): out[c] = np.maximum(out[c], cap) if c == 1 or still else out[c]
    return cv2.GaussianBlur(np.dstack(out), (0, 0), 0.8), L


def stripes(im, k, rng=random):
    a, L = keep(im, k); h, w = im.shape[:2]; r = rng.random()
    base = k[1] if r < .6 else (k[0] + k[1]) / 2 if r < .8 else np.array([rng.uniform(0, w), rng.uniform(0, h)]); c = base + np.array([rng.gauss(0, .15), rng.gauss(0, .08)]) * L
    ang = np.radians(rng.gauss(0, 5) if rng.random() < .7 else rng.uniform(0, 180)); u, v = np.array([np.cos(ang), np.sin(ang)]), np.array([-np.sin(ang), np.cos(ang)])
    n = rng.choice([1, 2, 3, 3, 4, 5]); t = rng.uniform(.018, .05) * L; g = t * rng.uniform(.6, 1.6); l = rng.uniform(.35, 1.2) * L; dark = rng.uniform(8, 80); lit = rng.uniform(150, 235) if rng.random() < .6 else None
    N, M = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32); box = lambda o, e: np.array([o - u * l / 2 - v * e / 2, o + u * l / 2 - v * e / 2, o + u * l / 2 + v * e / 2, o - u * l / 2 + v * e / 2])
    if lit and n > 1: q = np.int32(box(c, n * t + (n + 1) * g) * 16); cv2.fillPoly(N, [q], lit, cv2.LINE_AA, 4); cv2.fillPoly(M, [q], 1.0, cv2.LINE_AA, 4)
    for i in range(n): q = np.int32(box(c + v * (i - (n - 1) / 2) * (t + g), t) * 16); cv2.fillPoly(N, [q], dark, cv2.LINE_AA, 4); cv2.fillPoly(M, [q], 1.0, cv2.LINE_AA, 4)
    s = rng.uniform(.4, 1.1); N, M = cv2.GaussianBlur(N, (0, 0), s), cv2.GaussianBlur(M, (0, 0), s); z = M[..., None] * (1 - a); return np.clip(im * (1 - z) + (N / np.maximum(M, 1e-3))[..., None] * z, 0, 255).astype(np.uint8)


def slabs(im, k, rng=random):  # 黑色直立塊狀物：像 L005 槳後面的黑螢幕，多半在槳的下半段後面
    a, L = keep(im, k); h, w = im.shape[:2]; N, M = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    for _ in range(rng.choice([1, 1, 2, 3])):
        c = k[0] + (k[1] - k[0]) * rng.uniform(.35, 1.05) + np.array([rng.gauss(0, .10), rng.gauss(0, .08)]) * L; W, H = rng.uniform(.05, .28) * L, rng.uniform(.25, .7) * L; g = np.radians(rng.gauss(0, 6)); u, v = np.array([np.cos(g), np.sin(g)]), np.array([-np.sin(g), np.cos(g)]); d = rng.uniform(5, 55)
        q = lambda s: np.int32([(c + (x * W * s + rng.gauss(0, .01) * L) * u / 2 + y * H * s * v / 2) * 16 for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]); b = q(1); cv2.fillPoly(N, [b], d, cv2.LINE_AA, 4); cv2.fillPoly(M, [b], 1.0, cv2.LINE_AA, 4)
        if rng.random() < .4: cv2.fillPoly(N, [q(rng.uniform(.7, .92))], rng.uniform(20, 160), cv2.LINE_AA, 4)  # 有些是亮著的螢幕
    s = rng.uniform(.4, 1.1); N, M = cv2.GaussianBlur(N, (0, 0), s), cv2.GaussianBlur(M, (0, 0), s); z = M[..., None] * (1 - a); return np.clip(im * (1 - z) + (N / np.maximum(M, 1e-3))[..., None] * z, 0, 255).astype(np.uint8)


def darken(im, k, rng=random):  # 局部陰影：連槳一起變暗
    h, w = im.shape[:2]; L = max(8.0, float(np.hypot(*(k[0] - k[1])))); c = k[0] + (k[1] - k[0]) * rng.uniform(0, 1) + np.array([rng.gauss(0, .15), rng.gauss(0, .15)]) * L
    m = np.zeros((h, w), np.float32); n = rng.randint(4, 7); th = np.sort([rng.uniform(0, 2 * np.pi) for _ in range(n)]); R = [rng.uniform(.25, .7) * L for _ in range(n)]
    cv2.fillPoly(m, [np.int32([[c[0] + r * np.cos(x), c[1] + r * np.sin(x)] for r, x in zip(R, th)])], 1.0); m = cv2.GaussianBlur(m, (0, 0), max(1, rng.uniform(.05, .14) * L)); return (im * (1 - m * (1 - rng.uniform(.25, .7)))[..., None]).astype(np.uint8)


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
        if K is not None and len(K):
            h, w = labels["img"].shape[:2]; K = K[..., :2] * ((w, h) if I.normalized else 1); labels["img"] = np.ascontiguousarray(apply(labels["img"], K.astype(np.float32)))
        return old(self, labels)
    U.Albumentations.__call__ = call
