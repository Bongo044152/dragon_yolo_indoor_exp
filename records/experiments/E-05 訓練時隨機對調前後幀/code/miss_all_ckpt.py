"""E0、E2、E5 各 14 個 checkpoint 跑 V1、X01 同樣的 20 秒，數漏抓與大跳點（沒有標註）。

大跳點：端點偏離前後兩幀中點超過槳長 10%。
"""
import os; WORK, PERSISTENT = os.environ["WORK"], os.environ["PERSISTENT"]  # 當時主機上的資料夾
import csv
import subprocess

import cv2
import numpy as np
from ultralytics import YOLO

CLIPS = {"V1": (4501, 600, 1920, 1080), "X01": (1051, 600, 1920, 1080)}
RUNS = {"E0": "pts9n_AC960", "E2": "pts9p_3f960", "E5": "pts9s_swap960"}


def load(name, start, count, w, h):
    p = subprocess.Popen(["ffmpeg", "-v", "quiet", "-i", f"{WORK}/videos/{name}.mp4", "-fps_mode", "passthrough",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    colour = []
    for i in range(start + count + 1):
        b = p.stdout.read(w * h * 3)
        if i >= start - 1:
            colour.append(np.frombuffer(b, np.uint8).reshape(h, w, 3))
    p.kill()
    g = [cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) for a in colour]
    return colour[1:-1], [cv2.merge(g[i - 1:i + 2]) for i in range(1, len(g) - 1)]


DATA = {n: load(n, *c) for n, c in CLIPS.items()}
with open(f"{WORK}/out/miss_all_ckpt.csv", "w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["exp", "seed", "ep", "clip", "miss", "jumps"])
    for exp, run in RUNS.items():
        for seed in (2, 3):
            for ep in range(86, 99, 2):
                model = YOLO(f"{PERSISTENT}/w_keep/{run}_s{seed}/epoch{ep}.pt")
                for clip, (colour, three) in DATA.items():
                    ims = colour if exp == "E0" else three
                    k = np.full((len(ims), 2, 2), np.nan)
                    for a in range(0, len(ims), 16):
                        for j, r in enumerate(model(ims[a:a + 16], imgsz=960, conf=0.25, max_det=1, verbose=False)):
                            if len(r.boxes):
                                k[a + j] = r.keypoints.xy[0].cpu().numpy()
                    L = np.linalg.norm(k[:, 0] - k[:, 1], axis=1)[1:-1]
                    dev = np.linalg.norm(k[1:-1] - (k[2:] + k[:-2]) / 2, axis=2) / L[:, None]
                    out.writerow([exp, seed, ep, clip, int(np.isnan(k[:, 0, 0]).sum()), int((np.nan_to_num(dev) > .1).any(1).sum())])
                    f.flush()
print("ALL DONE")
