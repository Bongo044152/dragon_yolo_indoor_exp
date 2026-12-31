"""讓模型跑 val，座標存進 records/val/。只補還沒跑過的圖，舊的不動。run.py val、compare 發現沒跑過會自動呼叫。

用法: python tools/run.py predict 模型 ...
另外也跑 L027 片頭（1,202 幀，還沒有標註），逐幀座標先存著。"""
import csv
import os
import sys
from pathlib import Path

import cv2
import numpy as np

import val
from utils import models
from utils.video import probe

DATA = os.environ["DB_DATA"]
CLIP = f"{DATA}/exam/L027.mp4"


def missing(v: val.Val, name: str) -> list[val.Key]:
    done = val.predictions(name)
    return [k for k in v.labels if k not in done]


def images(v: val.Val, name: str, todo: list[val.Key]) -> None:
    from ultralytics import YOLO
    model = YOLO(models.weights(DATA, name))
    rows = []
    for b in range(0, len(todo), 16):
        part = todo[b:b + 16]
        for k, r in zip(part, model([cv2.imread(v.image[k]) for k in part], imgsz=960, conf=.25, max_det=1, verbose=False)):
            hit = len(r.boxes) > 0
            q = [f"{x:.6f}" for x in r.keypoints.xyn[0].cpu().numpy()[:2].ravel()] if hit else [""] * 4
            rows.append([*k, f"{float(r.boxes.conf[0]):.3f}" if hit else 0, *q])
    f = models.VAL / f"predictions/{name}.csv"
    new = not f.exists()
    with open(f, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerows([["set", "stem", "conf", "x1", "y1", "x2", "y2"]] * new + rows)


def clip(name: str, path: Path) -> None:
    """信心低到 0.01 都記，座標換算成 1920 寬。"""
    from infer import detect
    s = probe(CLIP)
    k = 1920 / s["width"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow("frame conf p1x p1y p2x p2y".split())
        for t, r in enumerate(detect(models.weights(DATA, name), CLIP, s["width"], s["height"], 0, 10 ** 9)):
            w.writerow([t, f"{r[0]:.3f}", *("" if np.isnan(x) else f"{x * k:.1f}" for x in r[1:])])


if __name__ == "__main__":
    v = val.load()
    for name in sys.argv[1:]:
        if todo := missing(v, name):
            images(v, name, todo)
            print(f"{name}：val {len(todo)} 張", flush=True)
        f = models.VAL / f"L027/{name}.csv"
        if not f.exists() and os.path.exists(CLIP):
            clip(name, f)
            print(f"{name}：L027 片頭", flush=True)
