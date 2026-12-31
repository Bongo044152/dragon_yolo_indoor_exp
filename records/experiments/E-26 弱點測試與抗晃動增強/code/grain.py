"""暗處雜訊：每幀各自的雜訊，一半先變暗；最後稍微糊掉，像手機降噪。

由 archive/analysis/shake/aug_shake.py 改寫，同樣亂數下輸出逐像素相同。"""
import random

import cv2
import numpy as np

from utils.transforms import Sample


def apply(s: Sample, p: float) -> Sample:
    if random.random() >= p:
        return s
    return Sample(grain(s.image, np.random.default_rng(random.getrandbits(31))), s.points)


def grain(im: np.ndarray, r: np.random.Generator) -> np.ndarray:
    h, w = im.shape[:2]
    x = im.astype(np.float32)
    if r.random() < .5:
        x = 255 * (x / 255) ** r.uniform(1.2, 2.4)
    noise = cv2.resize(r.standard_normal(im.shape, dtype=np.float32), (w, h))
    return cv2.GaussianBlur(np.clip(x + r.uniform(2, 14) * noise, 0, 255).astype(np.uint8), (0, 0), r.uniform(.4, .9))
