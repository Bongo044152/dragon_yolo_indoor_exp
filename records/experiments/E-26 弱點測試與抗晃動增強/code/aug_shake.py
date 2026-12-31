"""鏡頭晃動與暗處雜訊增強。輸入是三幀灰階 [t-1, t, t+1]，標註屬於中間那張，所以只動前後兩張。
為什麼：訓練影片全是腳架拍的，前後幀差 2 像素（正常速度手持）就有一成以上失敗；腳架實測 <0.1、手持慢動作約 0.5 像素。"""
import albumentations as A
import cv2
import numpy as np


class Shake(A.ImageOnlyTransform):
    """整張平移＋很小的旋轉縮放。一半是等速搖鏡（前後反方向），一半是亂抖。幅度 0.3～12 像素，對數均勻，小的比較多。"""

    def apply(self, img, seed=0, **kw):
        if img.ndim != 3 or img.shape[2] != 3:
            return img
        r = np.random.default_rng(seed)
        h, w = img.shape[:2]
        m, a = np.exp(r.uniform(np.log(.3), np.log(12))), r.uniform(0, 2 * np.pi)
        v = m * np.array([np.cos(a), np.sin(a)])
        pan = r.random() < .5
        c = list(cv2.split(img))
        for j, s in ((0, -1), (2, 1)):
            d = s * v + r.normal(0, .15 * m, 2) if pan else r.normal(0, .7 * m, 2)
            M = cv2.getRotationMatrix2D((w / 2, h / 2), r.normal(0, .02 * m), 1 + r.normal(0, .0003 * m))
            M[:, 2] += d
            c[j] = cv2.warpAffine(c[j], M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return cv2.merge(c)

    def get_params(self):
        return {"seed": int(self.py_random.randrange(2 ** 31))}


class Grain(A.ImageOnlyTransform):
    """每幀各自的雜訊，一半先變暗；最後稍微糊掉，像手機降噪。"""

    def apply(self, img, seed=0, **kw):
        r = np.random.default_rng(seed)
        x = img.astype(np.float32)
        if r.random() < .5:
            x = 255 * (x / 255) ** r.uniform(1.2, 2.4)
        n = cv2.resize(r.standard_normal((img.shape[0], img.shape[1], img.shape[2]), dtype=np.float32), (img.shape[1], img.shape[0]))
        return cv2.GaussianBlur(np.clip(x + r.uniform(2, 14) * n, 0, 255).astype(np.uint8), (0, 0), r.uniform(.4, .9))

    def get_params(self):
        return {"seed": int(self.py_random.randrange(2 ** 31))}


def augs():
    return [A.MotionBlur(blur_limit=(7, 21), p=0.3), Shake(p=0.4), Grain(p=0.2)]
