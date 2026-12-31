"""v1.2 的訓練集（1,994 張）＋ 18% 壓短的圖（比例同 gz2）。用法: python build_z13.py 來源 輸出"""
import os; WORK = os.environ["WORK"]  # 當時主機上的資料夾
import glob, os, sys
import cv2, numpy as np
sys.path.insert(0, f"{WORK}/v14")
from squeeze import warp, J
S, O = sys.argv[1:3]
for d in ("images/train", "labels/train"):
    os.makedirs(f"{O}/{d}", exist_ok=True)
    for f in os.scandir(f"{S}/{d}"):
        if not os.path.exists(x := f"{O}/{d}/{f.name}"): os.link(f.path, x)
os.makedirs(f"{O}/images/val", exist_ok=True); os.makedirs(f"{O}/labels/val", exist_ok=True)
for d in ("images/val", "labels/val"):
    for f in os.scandir(f"{S}/{d}"):
        if not os.path.exists(x := f"{O}/{d}/{f.name}"): os.link(f.path, x)
open(f"{O}/data_sigma.yaml", "w").write(open(f"{S}/data_sigma.yaml").read())
F = sorted(f for f in glob.glob(S + "/images/train/*.*") if f.endswith((".webp", ".png", ".jpg"))); rng = np.random.default_rng(13); n = 0
for i in rng.permutation(len(F)):
    if n == 359: break
    f = F[i]; im = cv2.imread(f); h, w = im.shape[:2]; z = open(f.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt").read().split(); p = np.array([[float(z[5]) * w, float(z[6]) * h], [float(z[8]) * w, float(z[9]) * h]])
    if np.hypot(*(p[1] - p[0])) < 60: continue
    im, p = warp(im, p, np.random.default_rng(int(i))); q = p.ravel(); m = .15 * np.hypot(*(p[1] - p[0])); x0, x1, y0, y1 = max(0, min(q[0], q[2]) - m), min(w, max(q[0], q[2]) + m), max(0, min(q[1], q[3]) - m), min(h, max(q[1], q[3]) + m); s = "z_" + os.path.basename(f).rsplit(".", 1)[0]
    cv2.imwrite(f"{O}/images/train/{s}.jpg", im, J); open(f"{O}/labels/train/{s}.txt", "w").write(f"0 {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f} {q[0] / w:.6f} {q[1] / h:.6f} 2 {q[2] / w:.6f} {q[3] / h:.6f} 2\n"); n += 1
print("Z13DONE", len(os.listdir(O + "/images/train")), n)
