"""聯合模型的骨架和 yolo11x-pose 自動標註一致到什麼程度（不是準確度）。用法: python skel_eval.py ds15j 名稱=權重 ...
輸出每個權重：划手偵測率、各部位與自動標註的距離中位（% 槳長）。"""
import glob, os, sys
import cv2, numpy as np
from ultralytics import YOLO
D = sys.argv[1]; files = sorted(glob.glob(f"{D}/images/val/*.webp")); PARTS = ("肩", "肘", "腕", "髖")
for name, w in (x.split("=", 1) for x in sys.argv[2:]):
    m = YOLO(w); E = [[] for _ in PARTS]; n = hit = 0
    for i in range(0, len(files), 16):
        fs = files[i:i + 16]
        for f, r in zip(fs, m([cv2.imread(f) for f in fs], imgsz=960, conf=0.25, max_det=1, classes=[1], verbose=False)):
            L = [l.split() for l in open(f.replace("/images/", "/labels/")[:-5] + ".txt").read().split("\n") if l]
            if len(L) < 2: continue
            h, wd = r.orig_shape; P = np.array(L[0][5:11], float).reshape(2, 3)[:, :2] * [wd, h]; S = np.linalg.norm(P[1] - P[0])
            G = np.array(L[1][5:], float).reshape(10, 3)[2:]; n += 1
            if not len(r.boxes): continue
            hit += 1; k = r.keypoints.xy[0].cpu().numpy()[2:]
            for j in range(8):
                if G[j, 2]: E[j // 2].append(100 * np.linalg.norm(k[j] - G[j, :2] * [wd, h]) / S)
    print(name, f"偵測 {hit}/{n}", " ".join(f"{p} {np.median(e):.1f}" for p, e in zip(PARTS, E)), flush=True)
