"""訓練。用法: python tools/run.py train --exp E-xx 名稱 --seed 2 [--base 權重] [--new amskr 的子集] [--epochs 9] [--dry]

不給 --base = 從 yolo11s-pose.pt 從頭練，輪數由更新次數（--steps，預設 45,000）換算；給 --base = 續練。
資料在 train/hb：人工標註（h_、r_）只存一份，訓練清單裡各重複三次，這才等於當初的配方。
--dry 只建清單、印設定，不訓練。"""
import argparse
import collections
import glob
import math
import os

DATA = os.environ["DB_DATA"]
ROOT = f"{DATA}/train/hb"
REPEAT = {"h": 3, "r": 3}  # h 人工 v13、r 人工短槳；a 自動標註、s 合成靜止；new 裡 m 短槳在動、s 靜止、k 人工靜止


def listing(part, kinds=None):
    out = []
    for f in sorted(glob.glob(f"{ROOT}/images/{part}/*.jpg")):
        k = os.path.basename(f)[0]
        if kinds is None or k in kinds:
            out += [f.replace("\\", "/")] * REPEAT.get(k, 1)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--base")
    ap.add_argument("--new", default="", help="加入哪些短槳新圖：m s k r 的任意組合")
    ap.add_argument("--epochs", type=int, default=9, help="續練輪數")
    ap.add_argument("--steps", type=int, default=45000, help="從頭練的更新次數")
    ap.add_argument("--batch", type=int, default=16, help="筆電 8GB 顯存只能用 8")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()

    old, new = listing("train"), listing("new", a.new) if a.new else []
    count = lambda x: dict(collections.Counter(os.path.basename(f)[0] for f in x))
    missing = [f for f in set(old + new) if not os.path.exists(f.replace("/images/", "/labels/")[:-3] + "txt")]
    assert not missing, missing[:3]
    nb = math.ceil(len(old + new) / a.batch)
    if a.base:
        hyp = dict(epochs=a.epochs, optimizer="MuSGD", lr0=.002, lrf=.05, warmup_epochs=.05, warmup_bias_lr=0., close_mosaic=4)
    else:
        ep = round(a.steps / nb)
        hyp = dict(epochs=ep, close_mosaic=max(1, round(ep * .1)), warmup_epochs=max(.05, 375 / nb))
    print(f"原有 {len(old)} {count(old)}；新圖 {len(new)} {count(new)}；每輪 {nb} 次；{hyp}", flush=True)
    if a.dry:
        raise SystemExit

    import albumentations as A
    from ultralytics import YOLO
    run = f"{DATA}/train/runs/{a.name}"
    os.makedirs(run)  # 已存在就報錯，不覆蓋舊的訓練
    open(f"{run}/list.txt", "w", encoding="utf-8").write("\n".join(old + new) + "\n")
    open(f"{run}/data.yaml", "w", encoding="utf-8").write(
        f"path: {ROOT}\ntrain: {run}/list.txt\nval: {run}/list.txt\nkpt_shape: [2, 3]\nflip_idx: [0, 1]\nkpt_oks_sigmas: [0.05, 0.05]\nnames:\n  0: paddle\n")
    base = "yolo11s-pose.pt" if not a.base else a.base if a.base.endswith(".pt") else f"{DATA}/weights/{a.base}.pt"
    YOLO(base).train(data=f"{run}/data.yaml", imgsz=960, batch=a.batch, seed=a.seed, workers=7, save_period=1, val=False, plots=False, **hyp,
                     project=f"{DATA}/train/runs", name=a.name, exist_ok=True, pose=1.2, flipud=0., hsv_h=0., hsv_s=0., bgr=.5,
                     augmentations=[A.MotionBlur(blur_limit=(7, 21), p=.3)])
    print("訓練完成", a.name)
