"""ds15 加上上半身骨架 → ds15j。類別 0 槳（點 0、1），類別 1 划手（點 2～9：左右肩、肘、腕、髖）。骨架由 yolo11x-pose 在中間通道（當前幀灰階）上自動產生，不是人工標註。
划手 = 手腕離握把端最近的人；最近的手腕超過 0.25 槳長就不標。用法: python make_joint.py ds15 ds15j"""
import glob, os, sys, random
import cv2, numpy as np
from ultralytics import YOLO
S, D = sys.argv[1:3]; UP = list(range(5, 13)); M = YOLO("yolo11x-pose.pt"); stat = {}; show = []
for part in ("train", "val"):
    os.makedirs(f"{D}/labels/{part}", exist_ok=True); n = ok = 0
    files = sorted(glob.glob(f"{S}/images/{part}/*.webp"))
    for i in range(0, len(files), 16):
        fs = files[i:i + 16]; ims = [np.repeat(cv2.imread(f)[:, :, 1:2], 3, 2) for f in fs]
        for f, im, r in zip(fs, ims, M(ims, imgsz=960, conf=0.3, verbose=False)):
            name = os.path.basename(f)[:-5]; line = open(f"{S}/labels/{part}/{name}.txt").read().strip(); v = line.split(); h, w = im.shape[:2]
            g = np.array([float(v[5]), float(v[6])]) * [w, h]; t = np.array([float(v[8]), float(v[9])]) * [w, h]; L = np.linalg.norm(t - g)
            out = [line + " 0 0 0" * 8]; n += 1; best = None
            if len(r.boxes):
                K = r.keypoints.data.cpu().numpy(); d = [min([np.linalg.norm(k[j, :2] - g) for j in (9, 10) if k[j, 2] > .3] or [1e9]) / L for k in K]; b = int(np.argmin(d))
                if d[b] <= .25: best = b
            if best is not None:
                ok += 1; k = K[best]; box = r.boxes.xywhn[best].cpu().numpy()
                pts = " ".join(f"{x / w:.6f} {y / h:.6f} 2" if c > .5 else "0 0 0" for x, y, c in k[UP])
                out.append(f"1 {' '.join(f'{z:.6f}' for z in box)} 0 0 0 0 0 0 {pts}")
                if part == "train": show.append((name, im, k, g, t))
            open(f"{D}/labels/{part}/{name}.txt", "w").write("\n".join(out) + "\n")
    stat[part] = (ok, n)
if not os.path.exists(f"{D}/images"): os.system(f"cp -al {S}/images {D}/images")
open(f"{D}/data_sigma.yaml", "w").write(f"path: {os.path.abspath(D)}\ntrain: images/train\nval: images/val\nkpt_shape: [10, 3]\nflip_idx: [0, 1, 3, 2, 5, 4, 7, 6, 9, 8]\nkpt_oks_sigmas: [{', '.join(['0.05'] * 10)}]\nnames:\n  0: paddle\n  1: rower\n")
random.seed(0); tiles = []
for name, im, k, g, t in random.sample(show, 16):
    im = im.copy(); cv2.line(im, tuple(g.astype(int)), tuple(t.astype(int)), (0, 255, 255), 4)
    for a, b in ((5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12)):
        if k[a, 2] > .5 and k[b, 2] > .5: cv2.line(im, tuple(k[a, :2].astype(int)), tuple(k[b, :2].astype(int)), (0, 255, 0) if a % 2 else (255, 128, 0), 5)
    im = cv2.resize(im, (480, 270)); cv2.putText(im, name, (6, 18), 0, .5, (0, 0, 255), 1); tiles.append(im)
cv2.imwrite(f"{D}/check.jpg", np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, 16, 4)]))
print("JOINT", stat)
