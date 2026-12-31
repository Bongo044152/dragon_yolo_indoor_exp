import os; WORK = os.environ["WORK"]  # 當時主機上的資料夾
import sys

import albumentations as A
from ultralytics import YOLO

name, model, imgsz, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
YOLO(model).train(
    data=f"{WORK}/dataset_3f/data_sigma.yaml", imgsz=imgsz, epochs=100, batch=16, seed=seed, workers=8, save_period=2,
    project=f"{WORK}/runs", name=name, exist_ok=True, pose=1.2, flipud=0.0, hsv_h=0.0, hsv_s=0.0, bgr=0.5,
    augmentations=[A.MotionBlur(blur_limit=(7, 21), p=0.3)])
