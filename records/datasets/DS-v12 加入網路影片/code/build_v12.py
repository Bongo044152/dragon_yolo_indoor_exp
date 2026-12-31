"""組 v12：三幀灰階 [t-1, t, t+1]。
train = v9 train（由原片重建，做法同 e2_3f/build_3f.py）+ 網路影片 1、2、5
val   = v9 val + 網路影片 3 + H01
eval/ 另存各 val 的 png 與 pts.txt，供評估腳本使用。
"""
import glob, json, math, os, re, shutil, subprocess
from collections import defaultdict

import cv2
import numpy as np

P = "runpod_backup/pts_v9"
SRC, EV, B06 = f"{P}/dataset_pts9", f"{P}/val_eval6", f"{P}/b06_val"
OUT = "data/v12"
SEARCH, MAX_DIFF, PAD = 40, 1.0, 0.15


def video_path(vid):
    if vid == "T001":
        return "runpod_backup/videos_extra/T001.mp4"
    return next(f"videos/{f}" for f in os.listdir("videos") if f.startswith(vid))


def stream(video):
    meta = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height:stream_side_data=rotation", "-of", "json", video]))["streams"][0]
    w, h = meta["width"], meta["height"]
    if any(abs(d.get("rotation", 0)) == 90 for d in meta.get("side_data_list", [])):
        w, h = h, w
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "4", "-i", video, "-fps_mode", "passthrough",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    i = 0
    while True:
        buf = p.stdout.read(w * h * 3)
        if len(buf) < w * h * 3:
            break
        yield i, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        i += 1
    p.kill()


def small(g):
    s = cv2.resize(g, (640, 360), interpolation=cv2.INTER_AREA).astype(np.float32)
    return s - s.mean()


def save(frames, split, stem, label, evaldir=None):
    im = cv2.merge(frames)
    png = [cv2.IMWRITE_PNG_COMPRESSION, 1]
    if split:
        cv2.imwrite(f"{OUT}/dataset/images/{split}/{stem}.png", im, png)
        open(f"{OUT}/dataset/labels/{split}/{stem}.txt", "w").write(label)
    if evaldir:
        os.makedirs(f"{OUT}/eval/{evaldir}", exist_ok=True)
        cv2.imwrite(f"{OUT}/eval/{evaldir}/{stem}.png", im, png)


def label_from_pts(path, w, h):
    p = {int(l.split()[0]): (float(l.split()[1]), float(l.split()[2])) for l in open(path).read().split("\n") if l.strip()}
    (x0, y0), (x1, y1) = p[0], p[1]
    L = math.hypot((x1 - x0) * w, (y1 - y0) * h)
    mx, my = PAD * L / w, PAD * L / h
    bx0, bx1 = max(0, min(x0, x1) - mx), min(1, max(x0, x1) + mx)
    by0, by1 = max(0, min(y0, y1) - my), min(1, max(y0, y1) + my)
    return (f"0 {(bx0+bx1)/2:.6f} {(by0+by1)/2:.6f} {bx1-bx0:.6f} {by1-by0:.6f} "
            f"{x0:.6f} {y0:.6f} 2 {x1:.6f} {y1:.6f} 2\n")


def build_v9():
    items = [(p, s, None) for s in ("train", "val") for p in sorted(glob.glob(f"{SRC}/images/{s}/*.jpg"))]
    items += [(p, None, "v9val") for p in sorted(glob.glob(f"{EV}/*.jpg"))]
    items += [(p, None, "b06") for p in sorted(glob.glob(f"{B06}/*.jpg"))]
    jobs = defaultdict(list)
    for path, split, ev in items:
        m = re.match(r"([A-Z]\d{2}|T001)(?:_hard)?_(\d+)\.jpg$", os.path.basename(path))
        jobs[m.group(1)].append((path, split, ev, int(m.group(2))))
    bad = []
    for vid, its in sorted(jobs.items()):
        wanted = {j for *_, i in its for j in range(i - SEARCH - 1, i + SEARCH + 2) if j >= 0}
        video, last = video_path(vid), max(wanted)
        S = {}
        for i, f in stream(video):
            if i in wanted:
                S[i] = small(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
            if i >= last:
                break
        D = []
        for path, *_, i in its:
            ref = small(cv2.imread(path, cv2.IMREAD_GRAYSCALE))
            D.append([np.abs(S[i + o] - ref).mean() if i + o in S else np.inf for o in range(-SEARCH, SEARCH + 1)])
        D = np.array(D)
        del S
        usual = int(np.median(np.argmin(D, axis=1)))
        offs = []
        for row in D:
            cand = np.flatnonzero(row <= row.min() + 0.01)
            offs.append(int(cand[np.argmin(np.abs(cand - usual))]))
        at = D[np.arange(len(its)), offs]
        msg = f"{vid}: n={len(its)} diff median={np.median(at):.2f} max={at.max():.2f} over={int((at > MAX_DIFF).sum())}"
        print(msg, flush=True)
        if at.max() > MAX_DIFF:
            bad.append(msg)
            continue
        ts = [it[3] + o - SEARCH for it, o in zip(its, offs)]
        need = {t + d for t in ts for d in (-1, 0, 1)}
        F, last = {}, max(need)
        for i, f in stream(video):
            if i in need:
                F[i] = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            if i >= last:
                break
        for (path, split, ev, _), t in zip(its, ts):
            stem = os.path.basename(path)[:-4]
            label = open(f"{SRC}/labels/{split}/{stem}.txt").read() if split else None
            save([F.get(t + d, F[t]) for d in (-1, 0, 1)], split, stem, label, ev)
            if ev:
                shutil.copyfile(path[:-4] + ".pts.txt", f"{OUT}/eval/{ev}/{stem}.pts.txt")
        del F
    shutil.copyfile(f"{EV}/meta.csv", f"{OUT}/eval/v9val/meta.csv")
    return bad


def build_folder(folder, pattern, split, evaldir):
    n = 0
    for pts in sorted(glob.glob(f"{folder}/*.pts.txt")):
        stem = os.path.basename(pts)[:-8]
        prefix, num = stem.rsplit("_", 1)
        fr = []
        for d in (-1, 0, 1):
            g = cv2.imread(f"{folder}/{prefix}_{int(num)+d:06d}.jpg", cv2.IMREAD_GRAYSCALE)
            fr.append(g)
        fr = [fr[1] if g is None else g for g in fr]
        h, w = fr[1].shape
        save(fr, split, stem, label_from_pts(pts, w, h), evaldir)
        if evaldir:
            shutil.copyfile(pts, f"{OUT}/eval/{evaldir}/{stem}.pts.txt")
        n += 1
    print(folder, pattern, n, flush=True)


shutil.rmtree(OUT, ignore_errors=True)
for s in ("train", "val"):
    os.makedirs(f"{OUT}/dataset/images/{s}")
    os.makedirs(f"{OUT}/dataset/labels/{s}")
bad = build_v9()
for i in (1, 2, 5):
    build_folder(f"data/web/online_videos_{i}", "train", "train", None)
build_folder("data/web/online_videos_3", "val", "val", "web3")
build_folder("hard/H01", "val", "val", "h01")
open(f"{OUT}/dataset/data_sigma.yaml", "w").write(
    "kpt_shape: [2, 3]\nflip_idx: [0, 1]\nnames:\n  0: paddle\n"
    "train: images/train\nval: images/val\nkpt_oks_sigmas: [0.05, 0.05]\n")
for s in ("train", "val"):
    print(s, len(os.listdir(f"{OUT}/dataset/images/{s}")))
print("FAILED " + str(bad) if bad else "ALL DONE")
