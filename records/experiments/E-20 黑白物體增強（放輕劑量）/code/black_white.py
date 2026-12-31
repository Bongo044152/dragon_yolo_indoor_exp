"""黑白物體增強：在槳後面放一塊黑、白或花紋，或把局部變暗、變亮。

由 archive/analysis/finetune/aug_bw.py（當時實際用的）改寫成好讀的版本，同樣亂數下輸出逐像素相同。
長度都以槳長 L 為單位，所以遠近的槳效果一致。"""
import random

import cv2
import numpy as np

from utils.transforms import Sample


def apply(s: Sample, chance: float, light: float) -> Sample:
    """每把槳有 chance 的機率加一種；其中 light 的比例是明暗，其餘是方塊。"""
    image = s.image
    h, w = image.shape[:2]
    for p in s.points:
        L = float(np.hypot(*(p[1] - p[0])))
        inside = all(0 <= x < w and 0 <= y < h for x, y in p)
        if L < 25 or not inside or random.random() >= chance:
            continue
        # 只處理槳附近
        cx, cy = (p[0] + p[1]) / 2
        r = int(1.3 * L)
        x0, x1 = max(int(cx) - r, 0), min(int(cx) + r, w)
        y0, y1 = max(int(cy) - r, 0), min(int(cy) + r, h)
        new = change(image[y0:y1, x0:x1], (p - [x0, y0]).astype(np.float32), L, light)
        if new is not None:
            image = image.copy()
            image[y0:y1, x0:x1] = new
    return Sample(image, s.points)


def change(im: np.ndarray, p: np.ndarray, L: float, light: float) -> np.ndarray | None:
    """試兩次；加完兩端還看得清楚才採用，否則回傳 None（不加）。"""
    f = im.astype(np.int16)
    still = (f.max(2) - f.min(2) > 12).mean() < .01  # 三幀幾乎一樣：分不出手和背景，方塊會蓋到手，只做明暗
    before = contrast(im, p, L)
    for _ in range(2):
        new = shade(im, p, L) if still or random.random() < light else block(im, p, L)
        if all(b >= min(12, .6 * a) for a, b in zip(before, contrast(new, p, L))):
            return new
    return None


def contrast(im: np.ndarray, p: np.ndarray, L: float) -> list[float]:
    """兩個端點各有多清楚：槳身和兩側背景的亮度差（當前幀）。"""
    gray = im[..., 1].astype(np.float32)
    along = (p[1] - p[0]) / L
    side = np.array([-along[1], along[0]])

    def mean(q: np.ndarray) -> float:
        return cv2.remap(gray, q[:, :1].astype(np.float32), q[:, 1:].astype(np.float32),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).mean()

    out = []
    for end, sign in ((p[0], 1), (p[1], -1)):
        on = end + np.linspace(.02, .12, 6)[:, None] * L * sign * along  # 從端點往槳身取 6 點
        c = mean(on)
        out.append(max(abs(c - mean(on + side * .05 * L)), abs(c - mean(on - side * .05 * L))))
    return out


def block(im: np.ndarray, p: np.ndarray, L: float) -> np.ndarray:
    """槳後面放一塊：黑 55%、白 15%、花紋 30%。三個通道畫同一塊，因為背景不會動。"""
    h, w = im.shape[:2]
    near_tip = random.random() < .75
    at = random.uniform(.6, 1.02) if near_tip else random.uniform(-.02, .4)  # 沿槳的位置，0 握把、1 槳尖
    c = p[0] + (p[1] - p[0]) * at + np.array([random.gauss(0, .06), random.gauss(0, .06)]) * L
    W, H = random.uniform(.2, .7) * L, random.uniform(.25, .65) * L
    tilt = random.gauss(0, .05)

    r = int(np.hypot(W, H) / 2 + 4)
    x0, x1 = max(int(c[0]) - r, 0), min(int(c[0]) + r, w)
    y0, y1 = max(int(c[1]) - r, 0), min(int(c[1]) + r, h)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return im
    y, x = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    u = (x - c[0]) * np.cos(tilt) + (y - c[1]) * np.sin(tilt)  # 方塊自己的座標
    v = -(x - c[0]) * np.sin(tilt) + (y - c[1]) * np.cos(tilt)

    dark, bright = random.uniform(8, 45), random.uniform(185, 240)
    kind = random.random()
    if kind < .55:
        color = np.full(x.shape, dark, np.float32)
    elif kind < .70:
        color = np.full(x.shape, bright, np.float32)
    else:
        color = dark + (bright - dark) * (pattern(u, v, L) > 0).astype(np.float32)

    soft = random.uniform(.5, 1.1)
    shape = ((abs(u) < W / 2) & (abs(v) < H / 2)).astype(np.float32)
    shape = cv2.GaussianBlur(shape, (0, 0), soft)
    color = cv2.GaussianBlur(color, (0, 0), soft)
    behind = shape[..., None] * (1 - foreground(im, p)[y0:y1, x0:x1])
    out = im.copy()
    out[y0:y1, x0:x1] = np.clip(im[y0:y1, x0:x1] * (1 - behind) + color[..., None] * behind, 0, 255)
    return out


def pattern(u: np.ndarray, v: np.ndarray, L: float) -> np.ndarray:
    """橫條、直條、格子、斜紋、波浪選一種。"""
    q = 2 * np.pi / max(random.uniform(.07, .16) * L, 4)
    a = random.uniform(0, 6.28)
    return random.choice((
        lambda: np.sin(q * u + a),
        lambda: np.sin(q * v + a),
        lambda: np.sin(q * u + a) * np.sin(q * v),
        lambda: np.sin(q * (u - v) * .7 + a),
        lambda: np.sin(q * (u + .5 * v) + 1.5 * np.sin(q * .3 * v + a)),
    ))()


def foreground(im: np.ndarray, p: np.ndarray) -> np.ndarray:
    """不能被方塊蓋住的地方，0～1，三個通道各一張：正在動的東西，加上槳本身。"""
    h, w = im.shape[:2]
    f = im.astype(np.float32)
    middle = np.median(f, axis=2)  # 三幀的中位數當背景
    L = max(8.0, float(np.hypot(*(p[0] - p[1]))))
    paddle = np.zeros((h, w), np.float32)
    cv2.line(paddle, tuple(int(x) for x in p[0]), tuple(int(x) for x in p[1]), 1.0, max(3, int(L * 0.045)), cv2.LINE_AA)

    masks = []
    for c in range(3):
        moving = np.clip((cv2.GaussianBlur(np.abs(f[..., c] - middle), (0, 0), 1.0) - 8) / 14, 0, 1)
        masks.append(cv2.dilate(moving, np.ones((3, 3), np.uint8)))
    still = max(m.mean() for m in masks) < 0.002
    for c in range(3):
        if c == 1 or still:  # 標註是當前幀的位置；沒在動時三幀的槳都在同一處
            masks[c] = np.maximum(masks[c], paddle)
    return cv2.GaussianBlur(np.dstack(masks), (0, 0), 0.8)


def shade(im: np.ndarray, p: np.ndarray, L: float) -> np.ndarray:
    """一塊不規則的範圍變暗或變亮，連槳一起。"""
    h, w = im.shape[:2]
    kind = random.random()
    if kind < .4:
        centers, size = [(p[0] + p[1]) / 2], .55  # 整把槳
    elif kind < .7:
        centers, size = [p[1]], .25               # 槳尖
    elif kind < .85:
        centers, size = [p[0]], .25               # 握把
    else:
        centers, size = [p[0], p[1]], .25         # 兩端
    mask = np.zeros((h, w), np.float32)
    n = 8                                         # 八邊形，角度和半徑都隨機
    for c in centers:
        angle = (np.arange(n) + np.array([random.uniform(-.25, .25) for _ in range(n)])) * 2 * np.pi / n
        radius = np.array([random.uniform(.8, 1.2) for _ in range(n)]) * size * L
        shift = np.array([random.gauss(0, .05), random.gauss(0, .05)]) * L
        cv2.fillPoly(mask, [np.int32(c + shift + np.c_[radius * np.cos(angle), radius * np.sin(angle)])], 1.)
    mask = cv2.GaussianBlur(mask, (0, 0), max(1, .05 * L))[..., None]
    if random.random() < .5:
        return np.clip(im * (1 - mask * random.uniform(.5, .8)), 0, 255).astype(np.uint8)
    b = random.uniform(.4, .7)
    return np.clip(im * (1 - mask * b) + 255 * mask * b, 0, 255).astype(np.uint8)
