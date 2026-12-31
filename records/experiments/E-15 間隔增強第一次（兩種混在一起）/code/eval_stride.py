"""同一張 val、同一份標註，前後幀間隔 1／2／4。用法: python eval_stride.py 權重 val影像資料夾(間隔1) stride資料夾 輸出.csv"""
import csv, glob, os, sys
import cv2, numpy as np
from ultralytics import YOLO

W, D, ST, OUT = sys.argv[1:5]
m, rows = YOLO(W), []
for p in sorted(glob.glob(os.path.join(D, "*.*"))):
    s = os.path.splitext(os.path.basename(p))[0]
    im = cv2.imread(p)
    h, w = im.shape[:2]
    v = open(os.path.join(D.replace("images", "labels"), s + ".txt")).read().split()
    q = np.array([float(v[i]) for i in (5, 6, 8, 9)]) * [w, h, w, h]
    L = np.hypot(*(q[2:] - q[:2]))
    X = [im] + [cv2.imread(os.path.join(ST, f"s{k}", s + ".webp")) for k in (2, 4)]
    assert all((x[:, :, 1] == im[:, :, 1]).all() for x in X), s
    for k, r in zip((1, 2, 4), m(X, imgsz=960, conf=0.25, max_det=1, verbose=False)):
        if len(r.boxes) == 0:
            rows.append([s, k, 1, "", "", ""]); continue
        z = r.keypoints.xy[0].cpu().numpy().ravel()
        a = lambda u: np.degrees(np.arctan2(u[3] - u[1], u[2] - u[0]))
        rows.append([s, k, 0, *(f"{np.hypot(*(z[i:i+2] - q[i:i+2])) / L:.5f}" for i in (0, 2)), f"{abs((a(z) - a(q) + 180) % 360 - 180):.3f}"])
with open(OUT, "w", newline="") as f:
    csv.writer(f).writerows([["stem", "stride", "miss", "e1", "e2", "ang"], *rows])
print("STRIDE DONE", len(rows))
