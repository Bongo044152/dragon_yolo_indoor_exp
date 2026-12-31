"""後製慢放對三幀模型的影響：同一張 val、同一份標註，只換前後幀。
通道 = [t-1, t, t+1]。慢放後相鄰幀變成重複幀或補出來的中間幀。用法: python slowmo.py 權重 val影像資料夾 輸出.csv"""
import csv, glob, os, sys
import cv2, numpy as np
from ultralytics import YOLO

W, D, OUT = sys.argv[1:4]
model = YOLO(W)
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
grid = None

def mid(a, b):  # 雙向光流各走一半再平均，類似 minterpolate
    global grid
    h, w = a.shape
    if grid is None or grid[0].shape != a.shape:
        grid = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    s = cv2.resize(a, None, fx=.5, fy=.5), cv2.resize(b, None, fx=.5, fy=.5)
    f, g = (cv2.resize(dis.calc(*p, None), (w, h)) * 2 for p in (s, s[::-1]))
    x = cv2.remap(a, grid[0] - f[..., 0] / 2, grid[1] - f[..., 1] / 2, cv2.INTER_LINEAR)
    y = cv2.remap(b, grid[0] - g[..., 0] / 2, grid[1] - g[..., 1] / 2, cv2.INTER_LINEAR)
    return cv2.addWeighted(x, .5, y, .5, 0)

rows = []
for p in sorted(glob.glob(os.path.join(D, "*.png"))):
    im = cv2.imread(p); a, b, c = cv2.split(im); h, w = b.shape
    v = open(p.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep)[:-4] + ".txt").read().split()
    q = np.array([float(v[i]) for i in (5, 6, 8, 9)]) * [w, h, w, h]
    L = np.hypot(q[2] - q[0], q[3] - q[1])
    X = {"orig": im, "dup2_first": cv2.merge([a, b, b]), "dup2_second": cv2.merge([b, b, c]), "dup4_mid": cv2.merge([b, b, b]),
         "blend2": cv2.merge([cv2.addWeighted(a, .5, b, .5, 0), b, cv2.addWeighted(b, .5, c, .5, 0)]),
         "flow2": cv2.merge([mid(a, b), b, mid(b, c)])}
    for k, r in zip(X, model(list(X.values()), imgsz=960, conf=.25, max_det=1, verbose=False)):
        if len(r.boxes):
            z = r.keypoints.xy[0].cpu().numpy().ravel()
            ang = lambda t: np.degrees(np.arctan2(t[3] - t[1], t[2] - t[0]))
            d = (ang(z) - ang(q) + 180) % 360 - 180
            rows.append([os.path.basename(p)[:-4], k, 0, np.hypot(*(z[:2] - q[:2])) / L, np.hypot(*(z[2:] - q[2:])) / L, abs(d)])
        else:
            rows.append([os.path.basename(p)[:-4], k, 1, "", "", ""])
with open(OUT, "w", newline="") as f:
    csv.writer(f).writerows([["stem", "variant", "miss", "e1", "e2", "ang"], *rows])
print("done", len(rows))
