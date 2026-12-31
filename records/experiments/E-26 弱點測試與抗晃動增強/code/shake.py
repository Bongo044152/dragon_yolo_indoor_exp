"""前後幀晃動：整張平移，加很小的旋轉縮放。標註屬於中間那幀，所以只動前後兩幀。

由 archive/analysis/shake/aug_shake.py 改寫，同樣亂數下輸出逐像素相同。"""
import random

import cv2
import numpy as np

from utils.transforms import Sample


def apply(s: Sample, p: float, size: list[float]) -> Sample:
    """p 是機率；size 是晃動幅度的範圍（像素），對數均勻，小的比較多。"""
    if random.random() >= p:
        return s
    return Sample(shake(s.image, np.random.default_rng(random.getrandbits(31)), *size), s.points)


def shake(im: np.ndarray, r: np.random.Generator, low: float, high: float) -> np.ndarray:
    h, w = im.shape[:2]
    m, angle = np.exp(r.uniform(np.log(low), np.log(high))), r.uniform(0, 2 * np.pi)
    move = m * np.array([np.cos(angle), np.sin(angle)])
    pan = r.random() < .5  # 一半是等速搖鏡（前後反方向），一半是亂抖
    out = list(cv2.split(im))
    for channel, sign in ((0, -1), (2, 1)):
        d = sign * move + r.normal(0, .15 * m, 2) if pan else r.normal(0, .7 * m, 2)
        T = cv2.getRotationMatrix2D((w / 2, h / 2), r.normal(0, .02 * m), 1 + r.normal(0, .0003 * m))
        T[:, 2] += d
        out[channel] = cv2.warpAffine(out[channel], T, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.merge(out)
