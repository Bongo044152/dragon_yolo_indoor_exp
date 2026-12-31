"""場景數實驗：同 train_plain.py，600 張練 332 輪，更新次數和 v1.2（1,994 張 × 100 輪）相同；暖身和關 mosaic 的輪數等比例放大，訓練中不跑 val。用法: python train_rooms.py 名稱 seed 資料集目錄 輸出目錄"""
import sys
import albumentations as A
from ultralytics import YOLO
if __name__ == "__main__":
    name, seed, ds, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    YOLO("yolo11s-pose.pt").train(data=f"{ds}/data_sigma.yaml", imgsz=960, epochs=332, batch=16, seed=seed, workers=8, save_period=6, val=False, close_mosaic=33, warmup_epochs=10, project=out, name=name, exist_ok=True,
                                  pose=1.2, flipud=0.0, hsv_h=0.0, hsv_s=0.0, bgr=0.5, augmentations=[A.MotionBlur(blur_limit=(7, 21), p=0.3)])
