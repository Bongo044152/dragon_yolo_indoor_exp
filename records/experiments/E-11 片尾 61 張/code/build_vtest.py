"""v_test = v12 + v11 的 61 張片尾姿勢（由原片重建三幀）。對幀方法沿用 build_v12.py。"""
import glob, os, shutil
from collections import defaultdict

import cv2
import numpy as np

# 借用 build_v12 的函式（不執行它的建置段）
exec(open("report/v12/scripts/build_v12.py", encoding="utf-8").read().split("shutil.rmtree(OUT")[0])

NEW, OUT = "runpod_backup/pts_v9/new61_e3", "data/v_test"
shutil.rmtree(OUT, ignore_errors=True)
shutil.copytree("data/v12", OUT, copy_function=os.link, ignore=shutil.ignore_patterns("*.cache"))
jobs = defaultdict(list)
for path in sorted(glob.glob(f"{NEW}/*.jpg")):
    vid, num = os.path.basename(path)[:-4].split("_")
    jobs[vid].append((path, int(num)))
total = 0
for vid, its in sorted(jobs.items()):
    wanted = {j for _, i in its for j in range(i - SEARCH - 1, i + SEARCH + 2)}
    S, last = {}, max(wanted)
    for i, f in stream(video_path(vid)):
        if i in wanted:
            S[i] = small(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
        if i >= last:
            break
    ts, worst = [], 0
    for path, i in its:
        ref = small(cv2.imread(path, cv2.IMREAD_GRAYSCALE))
        d = [np.abs(S[i + o] - ref).mean() if i + o in S else np.inf for o in range(-SEARCH, SEARCH + 1)]
        o = int(np.argmin(d))
        ts.append(i + o - SEARCH)
        worst = max(worst, d[o])
    print(f"{vid}: n={len(its)} diff max={worst:.2f}", flush=True)
    assert worst <= MAX_DIFF
    need = {t + k for t in ts for k in (-1, 0, 1)}
    F = {}
    for i, f in stream(video_path(vid)):
        if i in need:
            F[i] = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        if i >= max(need):
            break
    for (path, _), t in zip(its, ts):
        stem = os.path.basename(path)[:-4]
        assert not glob.glob(f"{OUT}/dataset/images/*/{stem}.png"), stem
        h, w = F[t].shape
        save([F.get(t + k, F[t]) for k in (-1, 0, 1)], "train", stem, label_from_pts(path[:-4] + ".pts.txt", w, h))
        total += 1
print("added", total, "train", len(glob.glob(f"{OUT}/dataset/images/train/*.png")), "val", len(glob.glob(f"{OUT}/dataset/images/val/*.png")))
