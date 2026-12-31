"""幽靈干擾線增強：會動的黑線／假槳，可能在真槳後面，也可能蓋到真槳。取代 aug_bg 的條紋；黑塊與局部陰影照舊。
輸入是三幀灰階 [t-1, t, t+1]，標註屬於中間通道 t，標註不改。線在三個通道的位置不同（等速移動＋旋轉），所以對模型來說它「在動」。
import 後呼叫 install()，掛點與 aug_bg 相同（mosaic、縮放平移之後，MotionBlur 之前）。"""
import random

import cv2
import numpy as np

import aug_bg_fast as bg

P_LINE, P_SLAB, P_DARK = 0.40, 0.30, 0.20
P_FRONT, P_STILL, P_PADDLE, P_NEAR = 0.40, 0.25, 0.40, 0.60  # 蓋在真槳前面、不動、假槳外形、（後面的線）靠近真槳
MAX_COVER = 0.35  # 蓋在前面時，最多遮住真槳的比例
CLEAR = 0.06  # 所有線（前、後，三幀都算）離每支槳的 p1、p2 至少這麼遠（占該槳長）
SUB = 5  # 每幀曝光時間內取幾個位置平均，快的線會糊掉


def pose(c, ang, l):
    u = np.array([np.cos(ang), np.sin(ang)]) * l / 2
    return np.array([c - u, c + u])


def shape(q, t, paddle):  # 外形的多邊形：黑線 = 長條；假槳 = 細桿＋較寬的槳葉
    d = q[1] - q[0]
    u = d / np.hypot(*d)
    v = np.array([-u[1], u[0]])
    bar = lambda a, b, w0, w1: np.array([a - v * w0 / 2, b - v * w1 / 2, b + v * w1 / 2, a + v * w0 / 2])
    if not paddle:
        return [bar(q[0], q[1], t, t)]
    n = q[0] + d * .68
    return [bar(q[0], n, t, t), bar(n, n + d * .08, t, t * 2.6), bar(n + d * .08, q[1], t * 2.6, t * 2.3)]


def cover(k, q, t):  # 線 q（粗 t）遮住真槳 k 的哪些位置（沿槳取 41 點）
    p = k[0] + (k[1] - k[0]) * np.linspace(0, 1, 41)[:, None]
    d = q[1] - q[0]
    s = np.clip(((p - q[0]) @ d) / (d @ d), 0, 1)
    return np.hypot(*(p - q[0] - s[:, None] * d).T) < t / 2


def near_ends(g, K, w):  # 三幀內有沒有碰到任何一支槳的端點
    for s in (-1.25, -1, -.5, 0, .5, 1, 1.25):
        q = pose(g["c"] + g["vel"] * s, g["ang"] + g["om"] * s, g["l"])
        d = q[1] - q[0]
        for k in K:
            a = np.clip(((k - q[0]) @ d) / (d @ d), 0, 1)
            if (np.hypot(*(k - q[0] - a[:, None] * d).T) < w / 2 + CLEAR * np.hypot(*(k[1] - k[0]))).any():
                return True
    return False


def plan(k, K, h, w, rng):  # 決定一條線；不合格就重抽
    L = max(8.0, float(np.hypot(*(k[1] - k[0]))))
    front, still, paddle = rng.random() < P_FRONT, rng.random() < P_STILL, rng.random() < P_PADDLE
    for _ in range(40):
        if front:  # 前景線就是要蓋到槳：中心靠在槳身上
            c = k[0] + (k[1] - k[0]) * rng.uniform(0, 1) + np.array([rng.gauss(0, .15), rng.gauss(0, .15)]) * L
        elif rng.random() < P_NEAR:
            c = k[0] + (k[1] - k[0]) * rng.uniform(0, 1.1) + np.array([rng.gauss(0, .25), rng.gauss(0, .25)]) * L
        else:
            c = np.array([rng.uniform(0, w), rng.uniform(0, h)])
        ang, l, t = rng.uniform(0, 2 * np.pi), rng.uniform(.5, 1.25) * L, rng.uniform(.018, .045) * L
        th, sp, om = rng.uniform(0, 2 * np.pi), 0 if still else rng.uniform(.005, .06) * L, 0 if still else np.radians(rng.gauss(0, 3))
        vel = np.array([np.cos(th), np.sin(th)]) * sp
        q = pose(c, ang, l)
        e = min(max(np.hypot(*(q[i] - k[0])), np.hypot(*(q[1 - i] - k[1]))) for i in (0, 1))
        if e < .2 * L:  # 幾乎和真槳重疊，標註會有歧義
            continue
        wide = t * (2.6 if paddle else 1)
        m = cover(k, q, wide)
        if front and (not m.any() or max(cover(o, q, wide).mean() for o in K) > MAX_COVER):
            continue
        g = dict(c=c, ang=ang, l=l, t=t, vel=vel, om=om, front=front, still=still, paddle=paddle, cover=float(m.mean()) if front else 0.0)
        if not near_ends(g, K, wide):
            return g
    return None


def lines(im, k, rng=random, info=None, K=None):  # K = 畫面裡所有的槳
    h, w = im.shape[:2]
    for _ in range(rng.choice([1, 1, 2])):
        g = plan(k, [k] if K is None else K, h, w, rng)
        if g is None:
            continue
        dark, tape = rng.uniform(5, 60), rng.uniform(150, 235) if rng.random() < .25 else None
        at = lambda s: pose(g["c"] + g["vel"] * s, g["ang"] + g["om"] * s, g["l"])
        pts = np.concatenate([np.concatenate(shape(at(s), g["t"], g["paddle"])) for s in (-1.25, -1, 0, 1, 1.25)])
        x0, y0, x1, y1 = box = bg._roi(pts, 16, h, w)
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        o, sg, N, M = np.array([x0, y0]), rng.uniform(.4, 1.1), [], []
        subs = [0] if g["still"] else np.linspace(-.25, .25, SUB)
        for ch in (-1, 0, 1):
            n = np.zeros((y1 - y0, x1 - x0), np.float32)
            m = n.copy()
            for s in subs:
                a, b = np.zeros_like(n), np.zeros_like(n)
                q = at(ch + s) - o
                for p in shape(q, g["t"], g["paddle"]):
                    p = np.int32(p * 16)
                    cv2.fillPoly(a, [p], dark, cv2.LINE_AA, 4)
                    cv2.fillPoly(b, [p], 1.0, cv2.LINE_AA, 4)
                if tape:
                    p = np.int32(shape(q[0] + (q[1] - q[0]) * np.array([[.3], [.36]]), g["t"], False)[0] * 16)
                    cv2.fillPoly(a, [p], tape, cv2.LINE_AA, 4)
                n += a / len(subs)
                m += b / len(subs)
            N.append(cv2.GaussianBlur(n, (0, 0), sg))
            M.append(cv2.GaussianBlur(m, (0, 0), sg))
        N, M = np.dstack(N), np.dstack(M)
        z = M if g["front"] else M * (1 - bg.keep(im, k, box))
        r = im[y0:y1, x0:x1]
        im = im.copy()
        im[y0:y1, x0:x1] = np.clip(r * (1 - z) + N / np.maximum(M, 1e-3) * z, 0, 255).astype(np.uint8)
        if info is not None:
            info.append(g)
    return im


def apply(im, K, rng=random):
    for k in K:
        if rng.random() < P_SLAB:
            im = bg.slabs(im, k, rng)
        if rng.random() < P_LINE:
            im = lines(im, k, rng, None, K)
        if rng.random() < P_DARK:
            im = bg.darken(im, k, rng)
    return im


def install():
    bg.apply = apply  # 沿用 aug_bg_fast 的掛法（只取類別 0 的前兩點）
    bg.install()
