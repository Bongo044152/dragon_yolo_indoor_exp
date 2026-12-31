"""「槳朝鏡頭變短」增強：沿槳身方向局部壓短，端點跟著算，粗細與遠處的人不變。三幀用同一個變形場。
為什麼：槳短於最長時的 0.7 倍時，新模型彼此分歧 14～29%（≥0.9 時 0.3%），而訓練資料裡這種畫面只有約 2～5%。
用法: python squeeze.py ads 來源組 新組 張數      新組 = 來源組的硬連結 ＋ 壓短的圖（檔名 z_ 開頭）"""
import glob, os, sys
from multiprocessing import Pool
import cv2, numpy as np

J = [cv2.IMWRITE_JPEG_QUALITY, 97, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]


def warp(im, p, rng):                       # p: 兩端點像素；回傳新圖、新端點
    h, w = im.shape[:2]; L = np.hypot(*(p[1] - p[0])); u = (p[1] - p[0]) / L; v = np.array([-u[1], u[0]]); k = rng.uniform(.35, .85); a = rng.uniform(0, 1); c = p[0] + a * L * u; R = 1.4 * L
    y, x = np.mgrid[0:h, 0:w].astype(np.float32); s = (x - c[0]) * u[0] + (y - c[1]) * u[1]; t = (x - c[0]) * v[0] + (y - c[1]) * v[1]
    g = np.interp(s, [-R, -k * a * L, k * (1 - a) * L, R], [-R, -a * L, (1 - a) * L, R]); g = np.where(abs(s) > R, s, g); d = (g - s) * np.exp(-np.maximum(abs(t) - .06 * L, 0) ** 2 / (2 * (.22 * L) ** 2))
    return cv2.remap(im, (x + d * u[0]).astype(np.float32), (y + d * u[1]).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), np.stack([c - k * a * L * u, c + k * (1 - a) * L * u])


def one(job):
    f, o, seed = job; cv2.setNumThreads(1); rng = np.random.default_rng(seed); im = cv2.imread(f); h, w = im.shape[:2]; z = open(f.replace("/images/", "/labels/")[:-4] + ".txt").read().split()
    p = np.array([[float(z[5]) * w, float(z[6]) * h], [float(z[8]) * w, float(z[9]) * h]])
    if np.hypot(*(p[1] - p[0])) < 60: return 0
    im, p = warp(im, p, rng); n = f"z_{os.path.basename(f)[:-6]}"; q = p.ravel(); m = .15 * np.hypot(*(p[1] - p[0])); x0, x1 = max(0, min(q[0], q[2]) - m), min(w, max(q[0], q[2]) + m); y0, y1 = max(0, min(q[1], q[3]) - m), min(h, max(q[1], q[3]) + m)
    cv2.imwrite(f"{o}/images/train/{n}.jpg", im, J)
    open(f"{o}/labels/train/{n}.txt", "w").write(f"0 {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f} {q[0] / w:.6f} {q[1] / h:.6f} 2 {q[2] / w:.6f} {q[3] / h:.6f} 2\n"); return 1


if __name__ == "__main__":
    R, S, N, K = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); o = f"{R}/{N}"
    for d in ("images", "labels"):
        os.makedirs(f"{o}/{d}/train", exist_ok=True)
        for f in os.scandir(f"{R}/{S}/{d}/train"):
            if not os.path.exists(x := f"{o}/{d}/train/{f.name}"): os.link(f.path, x)
    open(f"{o}/data_sigma.yaml", "w").write(open(f"{R}/{S}/data_sigma.yaml").read())
    F = sorted(glob.glob(f"{R}/{S}/images/train/*_0.jpg")); rng = np.random.default_rng(0); w = np.array([4. if os.path.basename(f)[0] in "sy" else 2. if os.path.basename(f)[2] == "L" else 1. for f in F])
    P = rng.choice(len(F), min(K, len(F)), replace=False, p=w / w.sum())
    with Pool(5) as p: n = sum(p.imap_unordered(one, [(F[i], o, int(i)) for i in P], chunksize=16))
    print("SQZDONE", n, len(os.listdir(o + "/images/train")), flush=True)
