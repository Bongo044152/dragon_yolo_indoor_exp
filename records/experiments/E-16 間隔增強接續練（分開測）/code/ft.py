"""接著練 30 輪，只比一件事：前後幀間隔。用法: python ft.py stride|ctrl|ttt seed 起點權重 資料集目錄 輸出目錄
stride = 間隔隨機 ±1／±2／±4；ctrl = 固定 ±1；ttt = 20% 三幀都用當前幀、80% ±1。其餘（v16、幽靈線增強、學習率）完全相同。
資料集目錄/stride/s2、s4 沒有檔案的圖退回 ±1（v16 約 13% 沒有 ±2、18% 沒有 ±4）。"""
import os, random, sys
import albumentations as A, numpy as np, ultralytics.data.base as base
from ultralytics import YOLO
import aug_ghost
STEPS, PROBS = (0, 1, 2, 4), {"stride": (0, .6, .2, .2), "ctrl": (0, 1, 0, 0), "ttt": (.2, .8, 0, 0)}
if __name__ == "__main__":
    group, seed, w, ds, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
    read = base.imread
    def imread(f, flags=1):
        if "/images/train/" in f:
            s = random.choices(STEPS, PROBS[group])[0]
            if s == 0: return np.repeat(read(f, flags=flags)[:, :, 1:2], 3, axis=2)
            if s > 1 and os.path.exists(g := f.replace("/images/train/", f"/stride/s{s}/")): f = g
        return read(f, flags=flags)
    base.imread = imread; aug_ghost.install(); print("GROUP", group, PROBS[group], flush=True)
    YOLO(w).train(data=f"{ds}/data_sigma.yaml", imgsz=960, epochs=30, batch=16, seed=seed, workers=8, save_period=2, project=out, name=f"{group}_s{seed}", exist_ok=True,
                  pose=1.2, flipud=0.0, hsv_h=0.0, hsv_s=0.0, bgr=0.5, optimizer="AdamW", lr0=0.0002, momentum=0.9, warmup_epochs=1.0, warmup_bias_lr=0.0,
                  augmentations=[A.MotionBlur(blur_limit=(7, 21), p=0.3)])
