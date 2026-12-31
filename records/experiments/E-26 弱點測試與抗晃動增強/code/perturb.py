"""找弱點：把沒練過的場景（教室 60、T001、H01）用各種方式弄壞，看哪一種讓模型失敗。標註跟著幾何變形算。
用法: python perturb.py 考題目錄 權重目錄 輸出.csv 組別(0 不弄壞|1|2|3) 模型名...   考題 = <目錄>/*.webp ＋ 同名 .txt（三通道 = t-1、t、t+1）"""
import csv
import glob
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from ultralytics import YOLO

cv2.setNumThreads(1)


def affine(M):
    """以槳的中心為原點做 2x2 變形，槳中心移到畫面中央附近，空白補灰。"""
    def f(im, q):
        h, w = im.shape[:2]
        c = q.mean(0)
        d = np.array([w, h]) * .5 * .5 + c * .5
        A = np.hstack([M, (d - M @ c)[:, None]])
        return cv2.warpAffine(im, A, (w, h), flags=cv2.INTER_AREA if abs(np.linalg.det(M)) < .6 else cv2.INTER_LINEAR, borderValue=(114, 114, 114)), q @ M.T + (d - M @ c)
    return f


def rot(a, s=1.):
    a = np.radians(a)
    return s * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def yaw(deg):
    """鏡頭往旁邊站：水平方向壓縮，並有近大遠小。"""
    def f(im, q):
        h, w = im.shape[:2]
        c = q.mean(0)
        fl = 1.1 * w
        a = np.radians(deg)
        K = np.array([[fl, 0, c[0]], [0, fl, c[1]], [0, 0, 1.]])
        R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        H = K @ R @ np.linalg.inv(K)
        o = H @ np.array([c[0], c[1], 1.])
        H = np.array([[1, 0, c[0] - o[0] / o[2]], [0, 1, c[1] - o[1] / o[2]], [0, 0, 1.]]) @ H  # 槳留在原位
        p = np.hstack([q, np.ones((2, 1))]) @ H.T
        return cv2.warpPerspective(im, H, (w, h), borderValue=(114, 114, 114)), p[:, :2] / p[:, 2:]
    return f


def tone(fn):
    lut = np.clip(fn(np.arange(256) / 255.) * 255, 0, 255).astype(np.uint8)
    return lambda im, q: (lut[im], q)


def jpeg(im, q):
    return cv2.merge([cv2.imdecode(cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, 12])[1], 0) for c in cv2.split(im)]), q


def noise(im, q):
    return np.clip(im + np.random.default_rng(0).normal(0, 18, im.shape), 0, 255).astype(np.uint8), q


def lowres(im, q):
    h, w = im.shape[:2]
    return cv2.resize(cv2.resize(im, (w // 3, h // 3), interpolation=cv2.INTER_AREA), (w, h)), q


def shake(px):
    """手持晃動：前後幀整張平移，中間幀不動。"""
    def f(im, q):
        r = np.random.default_rng(int(q.sum()))
        h, w = im.shape[:2]
        c = list(cv2.split(im))
        for j in (0, 2):
            a = r.uniform(0, 2 * np.pi)
            c[j] = cv2.warpAffine(c[j], np.float32([[1, 0, px * np.cos(a)], [0, 1, px * np.sin(a)]]), (w, h), borderMode=cv2.BORDER_REPLICATE)
        return cv2.merge(c), q
    return f


def grain(sd, gamma=1.):
    """暗處高感光的雜訊：先變暗再加雜訊，稍微糊掉（手機會降噪）。"""
    def f(im, q):
        x = 255 * (im / 255.) ** gamma + np.random.default_rng(int(q.sum())).normal(0, sd, im.shape)
        return cv2.GaussianBlur(np.clip(x, 0, 255).astype(np.uint8), (0, 0), .7), q
    return f


def portrait(im, q):
    h, w = im.shape[:2]
    cw = int(h * 9 / 16)
    x = int(np.clip(q[:, 0].mean() - cw / 2, 0, w - cw))
    z = 960 / h
    return cv2.resize(im[:, x:x + cw], (int(cw * z), 960)), (q - [x, 0]) * z


def block(frac):
    """槳身中段被擋住一截（不碰兩端）。"""
    def f(im, q):
        im = im.copy()
        L = np.hypot(*(q[1] - q[0]))
        a, b = q[0] + (.5 - frac / 2) * (q[1] - q[0]), q[0] + (.5 + frac / 2) * (q[1] - q[0])
        cv2.line(im, a.astype(int).tolist(), b.astype(int).tolist(), (150, 150, 150), int(.12 * L))
        return im, q
    return f


TESTS = {
    0: {"原圖": lambda im, q: (im, q)},
    1: {
        "原圖": lambda im, q: (im, q), "左右翻": lambda im, q: (im[:, ::-1].copy(), np.stack([im.shape[1] - 1 - q[:, 0], q[:, 1]], 1)),
        "轉 -15 度": affine(rot(-15)), "轉 -8 度": affine(rot(-8)), "轉 8 度": affine(rot(8)), "轉 15 度": affine(rot(15)),
        "站遠 0.6": affine(rot(0, .6)), "站遠 0.4": affine(rot(0, .4)), "站近 1.4": affine(rot(0, 1.4)), "站近 1.8": affine(rot(0, 1.8)),
        "變暗": tone(lambda x: x ** 2.2 * .7), "過曝": tone(lambda x: x ** .5 * 1.15), "低對比": tone(lambda x: .35 + .3 * x), "反光霧": tone(lambda x: .45 + .55 * x),
        "雜訊": noise, "失焦": lambda im, q: (cv2.GaussianBlur(im, (0, 0), 3), q), "低解析": lowres, "壓縮爛": jpeg,
        "三幀相同": lambda im, q: (cv2.merge([im[:, :, 1]] * 3), q),
    },
    2: {
        "斜拍 -30": yaw(-30), "斜拍 30": yaw(30), "斜拍 -45": yaw(-45), "斜拍 45": yaw(45),
        "晃 3px": shake(3), "晃 8px": shake(8), "晃 20px": shake(20),
        "雜訊 5": grain(5), "雜訊 10": grain(10), "暗＋雜訊 8": grain(8, 2.2), "暗＋雜訊 15": grain(15, 2.2),
        "直式畫面": portrait, "擋住中段 30%": block(.3), "擋住中段 60%": block(.6),
    },
    3: {"晃 0.5px": shake(.5), "晃 1px": shake(1), "晃 1.5px": shake(1.5), "晃 2px": shake(2), "晃 4px": shake(4), "晃 6px": shake(6)},
}

if __name__ == "__main__":
    D, W, out = sys.argv[1:4]
    T = TESTS[int(sys.argv[4])]
    F = sorted(glob.glob(D + "/*.webp"))
    IM = [cv2.imread(f) for f in F]
    Q = []
    for f, im in zip(F, IM):
        x = [float(c) for c in open(f[:-5] + ".txt").read().split()]
        Q.append(np.array([[x[5], x[6]], [x[8], x[9]]]) * [im.shape[1], im.shape[0]])
    nets = {m: YOLO(f"{W}/{m}.pt") for m in sys.argv[5:]}
    with open(out, "w", newline="") as fh, ThreadPoolExecutor(8) as ex:
        w = csv.writer(fh)
        w.writerow(["model", "kind", "stem", "conf", "err", "fail"])
        for k, fn in T.items():
            X = list(ex.map(lambda z: fn(*z), zip(IM, Q)))
            # 變形後端點跑出畫面的不算
            ok = [i for i, (im, q) in enumerate(X) if (q > 2).all() and (q[:, 0] < im.shape[1] - 2).all() and (q[:, 1] < im.shape[0] - 2).all()]
            for m, net in nets.items():
                n = 0
                for b in range(0, len(ok), 32):
                    J = ok[b:b + 32]
                    for i, r in zip(J, net.predict([X[i][0] for i in J], imgsz=960, conf=.25, max_det=1, verbose=False)):
                        q, s = X[i][1], os.path.basename(F[i])[:-5]
                        if len(r.boxes):
                            e = 100 * np.hypot(*(r.keypoints.xy[0].cpu().numpy() - q).T).max() / np.hypot(*(q[1] - q[0]))
                            w.writerow([m, k, s, round(float(r.boxes.conf[0]), 3), round(float(e), 2), int(e > 10)])
                            n += e > 10
                        else:
                            w.writerow([m, k, s, 0, "", 1])
                            n += 1
                print(k, m, len(ok), "失敗", int(n), flush=True)
    print("PERTURBDONE", flush=True)
