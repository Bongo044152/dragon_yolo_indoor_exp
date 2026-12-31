"""從零訓練 100 輪，乾淨的 v1.2 資料與設定（同 train_plain.py），只加一種間隔增強。用法: python scratch.py 名稱 seed 資料集目錄 輸出目錄
名稱 ttt0 = 20% 三幀都用當前幀；st0 = 間隔 ±1／±2／±4 各 60／20／20%（資料集目錄/stride/s2、s4 缺圖的退回 ±1）。對照就是 v1.2 本身。"""
import os, random, sys
import albumentations as A, numpy as np, ultralytics.data.base as base
from ultralytics import YOLO
STEPS, PROBS = (0, 1, 2, 4), {"ttt0": (.2, .8, 0, 0), "st0": (0, .6, .2, .2)}
if __name__ == "__main__":
    name, seed, ds, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]; P = PROBS[name.split("_")[0]]; read = base.imread
    def imread(f, flags=1):
        if "/images/train/" in f:
            s = random.choices(STEPS, P)[0]
            if s == 0: return np.repeat(read(f, flags=flags)[:, :, 1:2], 3, axis=2)
            if s > 1 and os.path.exists(g := f.replace("/images/train/", f"/stride/s{s}/")): f = g
        return read(f, flags=flags)
    base.imread = imread; print("GROUP", name, P, flush=True)
    YOLO("yolo11s-pose.pt").train(data=f"{ds}/data_sigma.yaml", imgsz=960, epochs=100, batch=16, seed=seed, workers=8, save_period=2, project=out, name=name, exist_ok=True,
                                  pose=1.2, flipud=0.0, hsv_h=0.0, hsv_s=0.0, bgr=0.5, augmentations=[A.MotionBlur(blur_limit=(7, 21), p=0.3)])
