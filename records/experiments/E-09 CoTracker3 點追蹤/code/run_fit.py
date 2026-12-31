import os; WORK, PERSISTENT = os.environ["WORK"], os.environ["PERSISTENT"]  # 當時主機上的資料夾
import glob, os, csv, json, subprocess, numpy as np, torch, cv2
from ultralytics import YOLO

D = f"{PERSISTENT}/pts_v4/val_eval"; OUT = f"{WORK}/ct/out_fit"; os.makedirs(OUT + "/videos", exist_ok=True)
stems = sorted(os.path.basename(p)[:-4] for p in glob.glob(f"{D}/T001_*.jpg")); stems = [s for s in stems if s != "T001_003669"]
bgr = [cv2.imread(f"{D}/{s}.jpg") for s in stems]; H, Wd = bgr[0].shape[:2]; T = len(bgr)
gt = np.zeros((T, 2, 2))
for i, s in enumerate(stems):
    for ln in open(f"{D}/{s}.pts.txt"):
        k, x, y = ln.split(); gt[i, int(k)] = (float(x) * Wd, float(y) * H)
L = np.linalg.norm(gt[:, 0] - gt[:, 1], axis=1)
STARTS = [0, 37, 74, 111, 148]
ym = YOLO(f"{PERSISTENT}/w_keep/pts9n_AC960_s2/epoch92.pt"); yp = {}
for s0 in STARTS:
    r = ym.predict(bgr[s0], imgsz=960, conf=0.25, max_det=1, verbose=False)[0]
    yp[s0] = r.keypoints.xy[0].cpu().numpy()[:, :2] if r.keypoints is not None and len(r.keypoints.xy) else None
del ym
video = torch.from_numpy(np.stack(bgr)[..., ::-1].copy()).permute(0, 3, 1, 2)[None].float().cuda()
ct = torch.hub.load(f"{WORK}/ct/co-tracker", "cotracker3_offline", source="local").to("cuda"); ct.interp_shape = (576, 768)
X0, X1, Y0, Y1 = 334, 1551, 103, 1016
v = video[..., Y0:Y1, X0:X1].contiguous(); off = np.array([X0, Y0])
RX0, RX1, RY0, RY1 = 448, 1436, 103, 1016  # user ROI

S_5 = [k / 6 for k in range(1, 6)]
S_19 = [round(0.05 * k, 3) for k in range(1, 20)]
S_END = sorted(set(S_19) | {round(0.02 * k, 3) for k in range(1, 10)} | {round(1 - 0.02 * k, 3) for k in range(1, 10)})
S_END = [s for s in S_END if 0 < s < 1]
CONFIGS = {"S1": (S_5, 0), "S2": (S_19, 0), "S3": (S_END, 0), "S3+roi80": (S_END, 80), "S3+roi40": (S_END, 40), "S3+roi20": (S_END, 20)}
VIDEO_CONFIGS = ("S1", "S3", "S3+roi40")

def roi_grid(sp):
    xs = np.arange(RX0 + sp / 2, RX1, sp); ys = np.arange(RY0 + sp / 2, RY1, sp)
    return np.array([(x, y) for y in ys for x in xs])

def fit(X, s, L0):
    """X (T,n,2) tracked points with known along-shaft fractions s; robust LS of P=(1-s)a+s b; returns a,b (T,2), resid (T,), w (T,n)"""
    A = np.stack([1 - s, s], 1); T_ = X.shape[0]; a = np.zeros((T_, 2)); b = np.zeros((T_, 2)); res = np.zeros(T_); W = np.ones((T_, len(s)))
    for t in range(T_):
        w = np.ones(len(s))
        for it in range(12):
            Aw = A * w[:, None]
            th = np.linalg.lstsq(Aw.T @ A, Aw.T @ X[t], rcond=None)[0]
            r = np.linalg.norm(X[t] - A @ th, axis=1)
            sig = max(1.4826 * np.median(r), 0.005 * L0); c = 4.685 * sig
            w = np.where(r < c, (1 - (r / c) ** 2) ** 2, 0.0); w = np.maximum(w, 1e-3)
        a[t], b[t] = th[0], th[1]; W[t] = w; res[t] = np.sqrt((w * r ** 2).sum() / w.sum())
    return a, b, res, W

def rank(x): return np.argsort(np.argsort(x)).astype(float)
rows = []; store = {}
for src in ("gt", "yolo"):
    for s0 in STARTS:
        base = gt[s0] if src == "gt" else yp[s0]
        if base is None: print("skip yolo miss", s0); continue
        p1, p2 = base
        for cname, (sl, sp) in CONFIGS.items():
            S = np.array([0.0, 1.0] + list(sl))
            P = np.concatenate([np.stack([p1, p2]), np.array([p1 + (p2 - p1) * k for k in sl])])
            if sp: P = np.concatenate([P, roi_grid(sp)])
            if (P[:, 0] < X0).any() or (P[:, 0] > X1).any() or (P[:, 1] < Y0).any() or (P[:, 1] > Y1).any():
                print("skip: query outside crop", src, s0, cname); continue
            q = torch.zeros(1, len(P), 3); q[0, :, 0] = s0; q[0, :, 1:] = torch.from_numpy(P - off).float()
            try:
                with torch.no_grad(): tr, _ = ct(v, queries=q.cuda(), backward_tracking=True)
            except torch.OutOfMemoryError:
                print("OOM", src, s0, cname, len(P), flush=True); torch.cuda.empty_cache(); continue
            tr = tr[0].cpu().numpy() + off; n = len(S); trs = tr[:, :n]
            L0 = np.linalg.norm(p1 - p2)
            a, b, res, W = fit(trs, S, L0)
            e1d = np.linalg.norm(trs[:, 0] - gt[:, 0], axis=1) / L * 100; e2d = np.linalg.norm(trs[:, 1] - gt[:, 1], axis=1) / L * 100
            e1f = np.linalg.norm(a - gt[:, 0], axis=1) / L * 100; e2f = np.linalg.norm(b - gt[:, 1], axis=1) / L * 100
            gv = gt[:, 1] - gt[:, 0]; fv = b - a
            ang = np.degrees(np.arccos(np.clip((gv * fv).sum(1) / (np.linalg.norm(gv, axis=1) * np.linalg.norm(fv, axis=1) + 1e-9), -1, 1)))
            lr = np.linalg.norm(fv, axis=1) / L
            far = int(np.argmax(np.where(S < 1, S, -1)))
            dv = trs[:, far] - trs[:, 0]; dv /= np.linalg.norm(dv, axis=1, keepdims=True)
            e2L0 = np.linalg.norm(trs[:, 0] + dv * L0 - gt[:, 1], axis=1) / L * 100
            for t in range(T):
                if t != s0: rows.append([src, cname, s0, t, abs(t - s0), e1d[t], e2d[t], e1f[t], e2f[t], ang[t], lr[t], res[t], e2L0[t]])
            if s0 == 0 and cname in VIDEO_CONFIGS: store[(src, cname)] = (trs, a, b, W, S, e1f, e2f)
            m = np.arange(T) != s0; mx = np.maximum(e1f, e2f)[m]
            rho = np.corrcoef(rank(res[m]), rank(mx))[0, 1]
            print(f"{src:4s} {cname:9s} s0={s0:3d} n={len(P):4d} | fit p1 med {np.median(e1f[m]):.2f} p2 med {np.median(e2f[m]):.2f} | max p95 {np.percentile(mx,95):.1f} >10%: {(mx>10).mean()*100:.1f}% | ang med {np.median(ang[m]):.2f} | direct p2 med {np.median(e2d[m]):.1f} | L0-extrap {np.median(e2L0[m]):.2f} | rho(resid,err) {rho:.2f}", flush=True)
            torch.cuda.empty_cache()

with open(f"{OUT}/fit_t001.csv", "w", newline="") as f:
    w_ = csv.writer(f); w_.writerow("source,config,start,frame,dist,e1_direct,e2_direct,e1_fit,e2_fit,angle_deg,len_ratio,resid_px,e2_extrapL0".split(","))
    w_.writerows([r[:4] + [r[4]] + [round(float(x), 3) for x in r[5:]] for r in rows])

# example images of the point layouts (start 0, gt)
p1, p2 = gt[0]
for cname in VIDEO_CONFIGS:
    sl, sp = CONFIGS[cname]; im = bgr[0].copy()
    if sp:
        for x, y in roi_grid(sp): cv2.circle(im, (int(x), int(y)), 4, (0, 165, 255), -1)
    for k in sl: x, y = p1 + (p2 - p1) * k; cv2.circle(im, (int(x), int(y)), 6, (0, 255, 255), -1); cv2.circle(im, (int(x), int(y)), 6, (0, 0, 0), 1)
    cv2.circle(im, tuple(int(c) for c in p1), 11, (0, 0, 255), -1); cv2.circle(im, tuple(int(c) for c in p2), 11, (255, 0, 0), -1)
    cv2.putText(im, f"{cname}: yellow=shaft pts ({len(sl)}) orange=ROI grid red=p1 blue=p2", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
    cv2.imwrite(f"{OUT}/layout_{cname.replace('+','_')}.jpg", cv2.resize(im, (960, 540)))

def render(key, path):
    trs, a, b, W, S, e1f, e2f = store[key]; I = lambda p: tuple(int(round(c)) for c in p)
    tmp = path + ".raw.mp4"; vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), 30, (960, 540))
    for t in range(T):
        im = bgr[t].copy()
        cv2.line(im, I(gt[t, 0]), I(gt[t, 1]), (255, 255, 255), 3)
        cv2.line(im, I(a[t]), I(b[t]), (0, 255, 0), 2)
        for i in range(2, len(S)): cv2.circle(im, I(trs[t, i]), 5, (0, 255, 255) if W[t, i] > 0.5 else (0, 128, 255), -1)  # yellow inlier, orange outlier
        cv2.circle(im, I(a[t]), 10, (0, 0, 255), -1); cv2.circle(im, I(b[t]), 10, (255, 0, 0), -1)
        im = cv2.resize(im, (960, 540))
        cv2.putText(im, f"{key[0]}-start {key[1]} f={t} fit p1 {e1f[t]:.1f}% p2 {e2f[t]:.1f}%", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        cv2.putText(im, "white=GT green=fitted segment red/blue=fitted p1/p2 yellow=inlier pts orange=outlier pts", (10, 520), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        vw.write(im)
    vw.release(); subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", path], check=True); os.remove(tmp)
for key in store: render(key, f"{OUT}/videos/fit_{key[0]}_{key[1].replace('+','_')}_start0.mp4")
print("DONE")
