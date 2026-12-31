import os; WORK, PERSISTENT = os.environ["WORK"], os.environ["PERSISTENT"]  # 當時主機上的資料夾
import glob, os, sys, csv, numpy as np, torch, cv2
from ultralytics import YOLO

D = f"{PERSISTENT}/pts_v4/val_eval"
W_YOLO = f"{PERSISTENT}/w_keep/pts9n_AC960_s2/epoch92.pt"
OUT = f"{WORK}/ct/out"; os.makedirs(OUT, exist_ok=True)
dev = "cuda"

stems = sorted(os.path.basename(p)[:-4] for p in glob.glob(f"{D}/T001_*.jpg"))
stems = [s for s in stems if s != "T001_003669"]
frames = [cv2.cvtColor(cv2.imread(f"{D}/{s}.jpg"), cv2.COLOR_BGR2RGB) for s in stems]
H, Wd = frames[0].shape[:2]
T = len(frames)
gt = np.zeros((T, 2, 2))
for i, s in enumerate(stems):
    for ln in open(f"{D}/{s}.pts.txt"):
        k, x, y = ln.split(); gt[i, int(k)] = (float(x) * Wd, float(y) * H)
L = np.linalg.norm(gt[:, 0] - gt[:, 1], axis=1)

# YOLO ep92 baseline
ym = YOLO(W_YOLO)
yp = np.full((T, 2, 2), np.nan)
for i in range(T):
    r = ym.predict(frames[i][:, :, ::-1], imgsz=960, conf=0.25, max_det=1, verbose=False)[0]
    if r.keypoints is not None and len(r.keypoints.xy):
        yp[i] = r.keypoints.xy[0].cpu().numpy()[:, :2]
ye = np.linalg.norm(yp - gt, axis=2) / L[:, None] * 100  # (T,2), nan = miss
del ym

video = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)[None].float().to(dev)
ct = torch.hub.load(f"{WORK}/ct/co-tracker", "cotracker3_offline", source="local").to(dev)

def grid(n, x0, x1, y0, y1):
    xs = np.linspace(x0, x1, n); ys = np.linspace(y0, y1, n)
    return np.array([(x, y) for y in ys for x in xs])

def build(p1, p2, support):
    pts = [p1, p2]
    ln = np.linalg.norm(p1 - p2)
    extra = []
    if "grid" in support:
        extra.append(grid(5, 0.1 * Wd, 0.9 * Wd, 0.1 * H, 0.9 * H))
    if "shaft" in support:
        extra.append(np.array([p1 + (p2 - p1) * k / 6 for k in range(1, 6)]))
    if "local" in support:
        r = 0.2 * ln
        for p in (p1, p2):
            extra.append(grid(8, p[0] - r, p[0] + r, p[1] - r, p[1] + r))
    return np.concatenate([np.stack(pts)] + extra) if extra else np.stack(pts)

SUPPORTS = {"none": "", "grid": "grid", "grid+shaft": "grid shaft", "grid+local": "grid local", "all": "grid shaft local"}
STARTS = [0, 37, 74, 111, 148]
rows = []
for src in ("gt", "yolo"):
    for s0 in STARTS:
        base = gt[s0] if src == "gt" else yp[s0]
        if np.isnan(base).any():
            print("skip (YOLO miss at start)", src, s0); continue
        for name, sup in SUPPORTS.items():
            P = build(base[0], base[1], sup)
            q = torch.zeros(1, len(P), 3)
            q[0, :, 0] = s0; q[0, :, 1:] = torch.from_numpy(P).float()
            with torch.no_grad():
                tr, vis = ct(video, queries=q.to(dev), backward_tracking=True)
            tr = tr[0, :, :2].cpu().numpy(); vis = vis[0, :, :2].cpu().numpy().squeeze(-1) if vis.ndim == 4 else vis[0, :, :2].cpu().numpy()
            e = np.linalg.norm(tr - gt, axis=2) / L[:, None] * 100
            for t in range(T):
                rows.append([src, name, s0, t, round(e[t, 0], 3), round(e[t, 1], 3), int(vis[t, 0]), int(vis[t, 1]),
                             "" if np.isnan(ye[s0, 0]) else round(ye[s0, 0], 3), "" if np.isnan(ye[s0, 1]) else round(ye[s0, 1], 3)])
            m = e[[t for t in range(T) if t != s0]]
            print(src, name, s0, "med p1/p2 %.2f %.2f  p95 %.2f %.2f  >10%%: %.1f%%" % (
                np.median(m[:, 0]), np.median(m[:, 1]), np.percentile(m[:, 0], 95), np.percentile(m[:, 1], 95),
                (np.maximum(m[:, 0], m[:, 1]) > 10).mean() * 100), flush=True)

with open(f"{OUT}/ct_t001.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow("source,support,start,frame,e1,e2,vis1,vis2,yolo_start_e1,yolo_start_e2".split(","))
    w.writerows(rows)
with open(f"{OUT}/yolo_t001.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["frame", "e1", "e2"])
    for t in range(T): w.writerow([t, ye[t, 0], ye[t, 1]])
print("DONE")
