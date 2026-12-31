import os; WORK, PERSISTENT = os.environ["WORK"], os.environ["PERSISTENT"]  # 當時主機上的資料夾
import csv, glob, os, shutil
import cv2, numpy as np
from ultralytics import YOLO
RUNS, EPS = ["pts9l_AC_s2", "pts9l_AC_s3"], list(range(86, 99, 2))
SHIFTS, SIZES = [-0.3, -0.15, 0.0, 0.15, 0.3], [512, 640, 768, 960, 1280]
EV, B06 = f"{PERSISTENT}/pts_v9/val_eval6", f"{PERSISTENT}/pts_v9/b06_val"
def load(s, im, pf):
    a = cv2.imread(im); h, w = a.shape[:2]
    p = {int(l.split()[0]): np.array([float(l.split()[1]) * w, float(l.split()[2]) * h]) for l in open(pf).read().strip().splitlines()}
    return (s, a, p[0], p[1])
G = {}
for m in csv.DictReader(open(f"{EV}/meta.csv", encoding="utf-8")):
    g = {"rare150": "T001"}.get(m["subset"], m["subset"]); s = m["stem"]
    G.setdefault(g, []).append(load(s, f"{EV}/{s}.jpg", f"{EV}/{s}.pts.txt"))
G["b06"] = [load(os.path.basename(f)[:-8], f[:-8] + ".jpg", f) for f in sorted(glob.glob(f"{B06}/*.pts.txt"))]
print({g: len(v) for g, v in G.items()}, flush=True)
os.makedirs(f"{WORK}/w", exist_ok=True)
with open(f"{WORK}/out/imgsz.csv", "w") as fh:
    fh.write("run,ep,imgsz,shift,group,stem,miss,e1,e2\n")
    for run in RUNS:
        for ep in EPS:
            w = f"{WORK}/w/{run}_{ep}.pt"; shutil.copyfile(f"{PERSISTENT}/w_keep/{run}/epoch{ep}.pt", w); model = YOLO(w)
            for sz in SIZES:
                for d in SHIFTS:
                    for g, it in G.items():
                        for a in range(0, len(it), 32):
                            ch = it[a:a + 32]
                            ims = [np.clip(x[1].astype(np.float32) + d * 255, 0, 255).astype(np.uint8) for x in ch]
                            for (s, _, g1, g2), r in zip(ch, model(ims, imgsz=sz, conf=0.25, max_det=1, verbose=False)):
                                L = np.linalg.norm(g1 - g2)
                                if len(r.boxes) == 0: fh.write(f"{run},{ep},{sz},{d},{g},{s},1,,\n"); continue
                                k = r.keypoints.xy[0].cpu().numpy()
                                fh.write(f"{run},{ep},{sz},{d},{g},{s},0,{np.linalg.norm(k[0]-g1)/L:.5f},{np.linalg.norm(k[1]-g2)/L:.5f}\n")
            fh.flush(); print(run, ep, flush=True)
print("ALL DONE", flush=True)
