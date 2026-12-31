"""訓練。設定同 v1.2，只換資料與長度；用「更新次數」決定輪數，各組練一樣久。每輪把 last.pt 存到 VAULT，關機後可續練。
用法: python train_auto.py 名稱 seed 資料集目錄 更新次數 [權重=yolo11s-pose.pt]"""
import os; WORK, VAULT = os.environ["WORK"], os.environ["VAULT"]  # 當時主機上的資料夾
import glob, math, os, shutil, sys
import albumentations as A
from ultralytics import YOLO

if __name__ == "__main__":
    name, seed, ds, steps = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]); w = sys.argv[5] if sys.argv[5:] else "yolo11s-pose.pt"
    nb = math.ceil(len(glob.glob(ds + "/images/train/*.jpg")) / 16); E = max(4, round(steps / nb)); bk = f"{VAULT}/backups/auto/{name}"; os.makedirs(bk, exist_ok=True)

    def keep(t):
        shutil.copyfile(t.last, bk + "/last.tmp"); os.replace(bk + "/last.tmp", bk + "/last.pt")
        if os.path.exists(t.csv): shutil.copyfile(t.csv, bk + "/results.csv")

    re = os.path.exists(bk + "/last.pt"); m = YOLO(bk + "/last.pt" if re else w); m.add_callback("on_model_save", keep)
    if re: m.train(resume=True)
    else:
        m.train(data=f"{ds}/data_sigma.yaml", imgsz=960, epochs=E, batch=16, seed=seed, workers=7, save_period=1 if E < 60 else max(1, E // 40), val=False, close_mosaic=max(1, round(E * .1)), warmup_epochs=max(.05, 375 / nb),
                project=f"{WORK}/v14/runs", name=name, exist_ok=True, pose=1.2, flipud=0.0, hsv_h=0.0, hsv_s=0.0, bgr=0.5, augmentations=[A.MotionBlur(blur_limit=(7, 21), p=0.3)])
    print("TRAINOK", name, E, nb, flush=True)
