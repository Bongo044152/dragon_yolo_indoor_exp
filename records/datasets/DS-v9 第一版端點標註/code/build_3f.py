"""由影片組出 E2（三幀灰階 [t-1, t, t+1]）與 E2c（同幀灰階 x3）的訓練集與 val。

每張圖各自比對現有 jpg 找出影片中的影格（編號偏移不一定固定），有任何一張對不上就不輸出該影片。
"""
import os; WORK, PERSISTENT = os.environ["WORK"], os.environ["PERSISTENT"]  # 當時主機上的資料夾
import glob
import json
import os
import re
import shutil
import subprocess
from collections import defaultdict
from multiprocessing import Pool

import cv2
import numpy as np

SRC, EV, B06 = f"{PERSISTENT}/pts_v9/dataset_pts9", f"{PERSISTENT}/pts_v9/val_eval6", f"{PERSISTENT}/pts_v9/b06_val"
W = f"{WORK}"
OUT = {"3f": (-1, 0, 1), "1g": (0, 0, 0)}
SEARCH = 40
MAX_DIFF = 1.0

ITEMS = [(p, f"labels/{s}") for s in ("train", "val") for p in sorted(glob.glob(f"{SRC}/images/{s}/*.jpg"))]
ITEMS += [(p, "eval") for p in sorted(glob.glob(f"{EV}/*.jpg")) + sorted(glob.glob(f"{B06}/*.jpg"))]


def small(g):
    s = cv2.resize(g, (640, 360), interpolation=cv2.INTER_AREA).astype(np.float32)
    return s - s.mean()


def decode(video, wanted):
    meta = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height:stream_side_data=rotation", "-of", "json", video]))["streams"][0]
    w, h = meta["width"], meta["height"]
    if any(abs(d.get("rotation", 0)) == 90 for d in meta.get("side_data_list", [])):
        w, h = h, w
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "2", "-i", video, "-fps_mode", "passthrough",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    got, i, last = {}, 0, max(wanted)
    while i <= last:
        buf = p.stdout.read(w * h * 3)
        if len(buf) < w * h * 3:
            break
        if i in wanted:
            got[i] = cv2.cvtColor(np.frombuffer(buf, np.uint8).reshape(h, w, 3), cv2.COLOR_BGR2GRAY)
        i += 1
    p.kill()
    return got


def do_video(job):
    vid, items = job
    cv2.setNumThreads(1)
    wanted = {j for _, _, i in items for j in range(i - SEARCH - 1, i + SEARCH + 2) if j >= 0}
    F = decode(f"{W}/videos/{vid}.mp4", wanted)
    S = {j: small(g) for j, g in F.items()}
    D = []  # 每張圖對各 offset 的差異
    for path, _, i in items:
        ref = small(cv2.imread(path, cv2.IMREAD_GRAYSCALE))
        D.append([np.abs(S[i + o] - ref).mean() if i + o in S else np.inf for o in range(-SEARCH, SEARCH + 1)])
    D = np.array(D)
    usual = int(np.median(np.argmin(D, axis=1)))
    offs_img = []  # 差異幾乎相同（靜止畫面）時，取最接近該影片常見偏移的那個
    for row in D:
        cand = np.flatnonzero(row <= row.min() + 0.01)
        offs_img.append(int(cand[np.argmin(np.abs(cand - usual))]))
    at = D[np.arange(len(items)), offs_img]
    off_list = [o - SEARCH for o in offs_img]
    hist = {o: off_list.count(o) for o in sorted(set(off_list))}
    msg = f"{vid}: n={len(items)} offsets={hist} diff median={np.median(at):.2f} max={at.max():.2f} over={int((at > MAX_DIFF).sum())}"
    if at.max() > MAX_DIFF:
        return False, msg
    for (path, dest, i), off in zip(items, off_list):
        stem = os.path.splitext(os.path.basename(path))[0]
        t = i + off
        for name, offs in OUT.items():
            im = cv2.merge([F.get(t + o, F[t]) for o in offs])
            if dest == "eval":
                cv2.imwrite(f"{W}/eval_{name}/{stem}.png", im, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            else:
                split = dest.split("/")[1]
                cv2.imwrite(f"{W}/dataset_{name}/images/{split}/{stem}.png", im, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    return True, msg


if __name__ == "__main__":
    for name in OUT:
        os.makedirs(f"{W}/eval_{name}", exist_ok=True)
        for s in ("train", "val"):
            os.makedirs(f"{W}/dataset_{name}/images/{s}", exist_ok=True)
            os.makedirs(f"{W}/dataset_{name}/labels/{s}", exist_ok=True)
            for f in glob.glob(f"{SRC}/labels/{s}/*.txt"):
                shutil.copyfile(f, f"{W}/dataset_{name}/labels/{s}/{os.path.basename(f)}")
        for f in glob.glob(f"{EV}/*.pts.txt") + glob.glob(f"{B06}/*.pts.txt"):
            shutil.copyfile(f, f"{W}/eval_{name}/{os.path.basename(f)}")
        shutil.copyfile(f"{EV}/meta.csv", f"{W}/eval_{name}/meta.csv")
        open(f"{W}/dataset_{name}/data_sigma.yaml", "w").write(
            f"path: {W}/dataset_{name}\nkpt_shape: [2, 3]\nflip_idx: [0, 1]\nnames:\n  0: paddle\n"
            "train: images/train\nval: images/val\nkpt_oks_sigmas: [0.05, 0.05]\n")
    jobs = defaultdict(list)
    for path, dest in ITEMS:
        m = re.match(r"([A-Z]\d{2}|T001)(?:_hard)?_(\d+)\.jpg$", os.path.basename(path))
        jobs[m.group(1)].append((path, dest, int(m.group(2))))
    print("images", len(ITEMS), "videos", len(jobs), flush=True)
    ok = True
    with Pool(3) as pool:
        for good, msg in pool.imap(do_video, sorted(jobs.items())):
            ok &= good
            print(msg, flush=True)
    print("ALL DONE" if ok else "FAILED", flush=True)
