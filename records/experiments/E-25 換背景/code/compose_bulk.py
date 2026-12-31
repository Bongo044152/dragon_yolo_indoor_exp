"""大量版第 3 步：換背景，存成和訓練圖相同的三通道灰階（t-1、t、t+1，長邊 960，無損 webp）＋標籤。

每張原料依「種類」各做一張，檔名 w<種類>_<代號>_<t>：
  p      貼回自己原本的背景（對照組：流程完全一樣，只是沒換背景）
  a、a2  室內照片    b、b2  戶外照片    d、d2  偏暗的照片
背景隨機裁切、翻轉、調亮度；槳融進背景看不見就換一張；三幀各加雜訊（真實畫面的背景不會完全一樣）。
船槳機遮罩：原料目錄有 mach_<代號>.png 就用，沒有就把 B13 的對齊過來。

用法: python compose_bulk.py 原料目錄 輸出目錄 室內目錄 戶外目錄 種類(逗號分隔) 分片 總片數
"""
import csv
import glob
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(HERE + "/compose.py").read().split("cv2.setNumThreads(1);")[0])
_src = open(HERE + "/compose.py").read()
exec(_src[_src.index("F = np.array("):_src.index("def one(i, r)")])  # 共用 cover、clean、paddle、flywheel、rope
cv2.setNumThreads(1)
SAMPLE = "report/bgswap/in/"


def small(x):
    r = 960 / max(x.shape[:2])
    return cv2.resize(x, (round(x.shape[1] * r), round(x.shape[0] * r)), interpolation=cv2.INTER_LINEAR)


def machine(I, v):
    if os.path.exists(f"{I}/mach_{v}.png"):
        return cv2.imread(f"{I}/mach_{v}.png", 0)
    a, m, b = cv2.imread(SAMPLE + "plate_B13.png", 0), cv2.imread(SAMPLE + "mach_B13.png", 0), cv2.imread(f"{I}/plate_{v}.png", 0)
    d = cv2.SIFT_create(4000)
    roi = np.zeros_like(a)
    roi[int(.55 * a.shape[0]):] = 255
    (ka, da), (kb, db) = d.detectAndCompute(a, roi), d.detectAndCompute(b, roi)
    P = [x for x, y in cv2.BFMatcher().knnMatch(da, db, k=2) if x.distance < .7 * y.distance]
    T, inl = cv2.estimateAffinePartial2D(np.float32([ka[x.queryIdx].pt for x in P]), np.float32([kb[x.trainIdx].pt for x in P]), ransacReprojThreshold=2)
    assert inl.sum() > 200, (v, int(inl.sum()))
    return cv2.warpAffine(m, T, (a.shape[1], a.shape[0]), flags=cv2.INTER_NEAREST)


def photo(f, rng, w, h):
    im = cv2.imread(f)
    H, W = im.shape[:2]
    z = rng.uniform(.65, 1)
    ch, cw = int(H * z), int(W * z)
    y, x = rng.integers(0, H - ch + 1), rng.integers(0, W - cw + 1)
    im = im[y:y + ch, x:x + cw]
    return np.clip(cover(im[:, ::-1] if rng.random() < .5 else im, w, h) * rng.uniform(.75, 1.2), 0, 255)


def visible(gray, q, off):
    """沒被擋住的槳身，有幾成和兩旁的背景差 15 個灰階以上。"""
    p, e = q[:2], q[2:]
    L = np.hypot(*(e - p))
    n = np.array([-(e - p)[1], (e - p)[0]]) / L
    ok = []
    for s in np.linspace(.03, .97, 48):
        g = []
        for o in (0, .03 * L, -.03 * L):
            x, y = (p + s * (e - p) + n * o).astype(int)
            x, y = np.clip(x, 0, gray.shape[1] - 1), np.clip(y, 0, gray.shape[0] - 1)
            g.append(gray[y, x])
            if o == 0:
                hid = off[y, x]
        if not hid:
            ok.append(min(abs(g[0] - g[1]), abs(g[0] - g[2])) > 15)
    return float(np.mean(ok)) if ok else 1.


class Maker:
    def __init__(self, I, room, outdoor):
        globals()["I"] = I  # clean() 用全域的 I 找乾淨背景
        self.I, self.M, self.C = I, [], {}
        for f in sorted(glob.glob(I + "/meta_*.csv")):
            self.M += list(csv.DictReader(open(f)))
        A, B = sorted(glob.glob(room + "/*.jpg")), sorted(glob.glob(outdoor + "/*.jpg"))
        dark = [f for f in A + B if cv2.imread(f, cv2.IMREAD_REDUCED_GRAYSCALE_8).mean() < 75]
        self.BG = {"a": A, "b": B, "d": dark}

    def layers(self, r):
        """一張原料的三幀，各拆成（實心前景 a、半透明前景 a、半透明前景的光）。"""
        I, v, t = self.I, r["vid"], int(r["t"])
        b = f"{I}/{v}_{t:06d}_"
        Q = [np.array([float(r[c]) for c in g], np.float32) for g in (("a1", "b1", "a2", "b2"), ("x1", "y1", "x2", "y2"), ("c1", "d1", "c2", "d2"))]
        Cs = [cv2.imread(f"{b}{j}.jpg").astype(np.float32) for j in range(3)]
        ps = [cv2.imread(f"{b}{j}_person.png", 0) for j in range(3)]
        if min(p.mean() for p in ps) < 2:
            return None
        if v not in self.C:
            L = [x for x in self.M if x["vid"] == v]
            U = [f"{I}/{v}_{int(x['t']):06d}_1_person.png" for x in L[::max(1, len(L) // 14)]]
            self.C[v] = (machine(I, v), [cv2.imread(f, 0) for f in U if os.path.exists(f)])
        mac, U = self.C[v]
        B = clean(v, U + ps)
        wheel = flywheel(mac)
        mf = cv2.GaussianBlur(cv2.erode(mac, np.ones((3, 3), np.uint8)), (0, 0), 1.2).astype(np.float32) / 255
        F3 = []
        for j in range(3):
            pf = cv2.GaussianBlur(cv2.erode(ps[j], np.ones((5, 5), np.uint8)), (0, 0), 1.6).astype(np.float32) / 255
            pa = paddle(Cs[j], B, Q[j], cv2.dilate(ps[j], np.ones((9, 9), np.uint8)) > 0)
            ro = rope(Cs[j], B, Q[j], wheel, (ps[j] > 127) | (mac > 0))
            sf = np.maximum(pa, ro)[..., None]
            F3.append((np.maximum(pf, mf)[..., None], sf, np.clip(Cs[j] - (1 - sf) * B, 0, sf * 255)))
        return Q[1], Cs, F3, B, (ps[1] > 127) | (mac > 0)

    def blend(self, N, Cs, F3, rng):
        h, w = N.shape[:2]
        lum = float(np.clip((N.mean() / 125) ** .35, .8, 1.15))
        out = []
        for C, (hd, sf, sg) in zip(Cs, F3):
            n = np.clip(N + rng.normal(0, 1.5, (h, w, 1)), 0, 255)
            im = (sg + (1 - sf) * n / lum) * (1 - hd) + C * hd
            im = np.where(1 - (1 - hd) * (1 - sf) > .02, im * lum, n)
            out.append(cv2.cvtColor(np.clip(im, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY))
        return out

    def make(self, r, kinds, O):
        v, t = r["vid"], int(r["t"])
        name = lambda z: f"{O}/w{z}_{v}_{t:06d}"
        todo = [z for z in kinds if not os.path.exists(name(z) + ".txt")]
        if not todo:
            return
        X = self.layers(r)
        if X is None:
            return print("人切壞", v, t, flush=True)
        q, Cs, F3, B, off = X
        h, w = B.shape[:2]
        for z in todo:
            rng = np.random.default_rng([sum(map(ord, v + z)), t])
            best = (-1, None)
            for _ in range(1 if z == "p" else 8):
                N = B if z == "p" else photo(self.BG[z[0]][rng.integers(len(self.BG[z[0]]))], rng, w, h)
                g = self.blend(N, Cs, F3, rng)
                s = visible(cv2.GaussianBlur(g[1], (0, 0), 1.5).astype(np.float32), q, off)
                if s > best[0]:
                    best = (s, g)
                if s >= .6:
                    break
            if best[0] < .4 and z != "p":
                print("槳看不見", z, v, t, round(best[0], 2), flush=True)
                continue
            m = .15 * np.hypot(q[2] - q[0], q[3] - q[1])
            x0, x1, y0, y1 = max(0, min(q[0], q[2]) - m), min(w, max(q[0], q[2]) + m), max(0, min(q[1], q[3]) - m), min(h, max(q[1], q[3]) + m)
            cv2.imwrite(name(z) + ".webp", cv2.merge([small(x) for x in best[1]]), [cv2.IMWRITE_WEBP_QUALITY, 101])
            c = ((x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h)
            open(name(z) + ".txt", "w").write("0 " + " ".join(f"{k:.6f}" for k in c) + f" {q[0] / w:.6f} {q[1] / h:.6f} 2 {q[2] / w:.6f} {q[3] / h:.6f} 2\n")


if __name__ == "__main__":
    I, O, room, outdoor, kinds, k, K = sys.argv[1:8]
    os.makedirs(O, exist_ok=True)
    m = Maker(I, room, outdoor)
    n = 0
    for r in m.M[int(k)::int(K)]:
        if all(os.path.exists(f"{I}/{r['vid']}_{int(r['t']):06d}_{j}_person.png") for j in range(3)):
            m.make(r, kinds.split(","), O)
            n += 1
    print("COMPDONE", k, n, flush=True)
