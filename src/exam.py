"""讓權重考試：702 張考題＋L027 片頭 1,202 幀，座標存進 results/。用法: python tools/run.py exam 名稱 [權重.pt]

權重預設是 weights/<名稱>.pt。考完用 python tools/run.py score 名稱 看成績。"""
import csv
import glob
import os
import sys

import cv2
import numpy as np
from ultralytics import YOLO

from infer import detect, probe

DATA = os.environ["DB_DATA"]


def exam_images(model, name, path):
    files = sorted(glob.glob(f"{DATA}/exam/images/*.webp"))
    assert len(files) == 706, len(files)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "set", "stem", "conf", "x1", "y1", "x2", "y2"])
        for b in range(0, len(files), 16):
            part = files[b:b + 16]
            for f, r in zip(part, model([cv2.imread(x) for x in part], imgsz=960, conf=.25, max_det=1, verbose=False)):
                group, stem = os.path.basename(f)[:-5].split("__", 1)
                hit = len(r.boxes) > 0
                q = [f"{v:.6f}" for v in r.keypoints.xyn[0].cpu().numpy()[:2].ravel()] if hit else [""] * 4
                w.writerow([name, group, stem, f"{float(r.boxes.conf[0]):.3f}" if hit else 0, *q])


def exam_clip(weights, name, path):
    """L027：沒有標註，只數漏抓。信心低到 0.01 都記，座標換算成 1920 寬。"""
    src = f"{DATA}/exam/L027.mp4"
    s = probe(src)
    k = 1920 / s["width"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow("frame model conf p1x p1y p2x p2y".split())
        for t, r in enumerate(detect(weights, src, s["width"], s["height"], 0, 10 ** 9)):
            w.writerow([t, name, f"{r[0]:.3f}", *("" if np.isnan(x) else f"{x * k:.1f}" for x in r[1:])])


if __name__ == "__main__":
    name = sys.argv[1]
    weights = sys.argv[2] if len(sys.argv) > 2 else f"{DATA}/weights/{name}.pt"
    out = [f"{DATA}/results/{k}_{name}.csv" for k in ("val", "L027")]
    if any(map(os.path.exists, out)):
        sys.exit(f"{name} 已經有成績，不覆蓋。要重考請換名稱。")
    m = YOLO(weights)
    exam_images(m, name, out[0])
    print("702 張考完", flush=True)
    exam_clip(weights, name, out[1])
    print(f"完成。看成績：python tools/run.py score {name}")
