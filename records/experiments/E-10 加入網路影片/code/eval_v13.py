"""在租用 GPU 上評估 v12 與基準（pts9s_swap960，v9 資料）。輸出 eval.csv，格式同 results_v10。"""
import os; RHOME = os.environ["RHOME"]  # 當時主機上的資料夾
import csv, glob, os

import cv2
import numpy as np
from ultralytics import YOLO

os.chdir(f"{RHOME}/v12")


def load(stem, folder):
    a = cv2.imread(f"{folder}/{stem}.png")
    h, w = a.shape[:2]
    p = {int(l.split()[0]): np.array([float(l.split()[1]) * w, float(l.split()[2]) * h])
         for l in open(f"{folder}/{stem}.pts.txt").read().strip().splitlines()}
    return stem, a, p[0], p[1]


G = {}
for m in csv.DictReader(open("eval/v9val/meta.csv", encoding="utf-8")):
    G.setdefault({"rare150": "T001"}.get(m["subset"], m["subset"]), []).append(load(m["stem"], "eval/v9val"))
for g in ("b06", "web3", "h01"):
    G[g] = [load(os.path.basename(f)[:-8], f"eval/{g}") for f in sorted(glob.glob(f"eval/{g}/*.pts.txt"))]
print({g: len(v) for g, v in G.items()}, flush=True)
with open(f"{RHOME}/v13/eval.csv", "w") as fh:
    fh.write("run,ep,imgsz,shift,group,stem,miss,e1,e2\n")
    for d in sorted(glob.glob(f"{RHOME}/v13/keep/*")):
        run = os.path.basename(d)
        for ep in range(86, 99, 2):
            model = YOLO(f"{d}/epoch{ep}.pt")
            for g, it in G.items():
                for a in range(0, len(it), 32):
                    ch = it[a:a + 32]
                    res = model([x[1] for x in ch], imgsz=960, conf=0.25, max_det=1, verbose=False)
                    for (s, _, g1, g2), r in zip(ch, res):
                        L = np.linalg.norm(g1 - g2)
                        if len(r.boxes) == 0:
                            fh.write(f"{run},{ep},960,0.0,{g},{s},1,,\n")
                            continue
                        k = r.keypoints.xy[0].cpu().numpy()
                        fh.write(f"{run},{ep},960,0.0,{g},{s},0,{np.linalg.norm(k[0]-g1)/L:.5f},{np.linalg.norm(k[1]-g2)/L:.5f}\n")
            print(run, ep, flush=True)
print("ALL DONE", flush=True)
