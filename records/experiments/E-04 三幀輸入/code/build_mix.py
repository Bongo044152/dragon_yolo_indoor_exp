"""v9-mix：R 取 t-1、G 取 t、B 取 t+1 的原色。

影格編號用 dataset_3f / eval_3f 反查：彩色幀轉灰階後三個 channel 必須和既有 PNG 完全相同。
"""
import os; WORK, PERSISTENT = os.environ["WORK"], os.environ["PERSISTENT"]  # 當時主機上的資料夾
import glob
import json
import os
import re
import shutil
import subprocess
from collections import defaultdict

import cv2
import numpy as np

W = f"{WORK}"
ITEMS = [(p, f"images/{s}") for s in ("train", "val") for p in sorted(glob.glob(f"{W}/dataset_3f/images/{s}/*.png"))]
ITEMS += [(p, "eval") for p in sorted(glob.glob(f"{W}/eval_3f/*.png"))]


def decode(video, wanted):
    meta = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height:stream_side_data=rotation", "-of", "json", video]))["streams"][0]
    w, h = meta["width"], meta["height"]
    if any(abs(d.get("rotation", 0)) == 90 for d in meta.get("side_data_list", [])):
        w, h = h, w
    p = subprocess.Popen(["ffmpeg", "-v", "quiet", "-i", video, "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                         stdout=subprocess.PIPE)
    got, i, last = {}, 0, max(wanted)
    while i <= last:
        buf = p.stdout.read(w * h * 3)
        if len(buf) < w * h * 3:
            break
        if i in wanted:
            got[i] = np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy()
        i += 1
    p.kill()
    return got


for s in ("train", "val"):
    os.makedirs(f"{W}/dataset_mix/images/{s}", exist_ok=True)
    shutil.copytree(f"{W}/dataset_3f/labels/{s}", f"{W}/dataset_mix/labels/{s}", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("*.cache"))
os.makedirs(f"{W}/eval_mix", exist_ok=True)
open(f"{W}/dataset_mix/data_sigma.yaml", "w").write(
    open(f"{W}/dataset_3f/data_sigma.yaml").read().replace("dataset_3f", "dataset_mix"))

jobs = defaultdict(list)
for path, dest in ITEMS:
    m = re.match(r"([A-Z]\d{2}|T001)(?:_hard)?_(\d+)\.png$", os.path.basename(path))
    jobs[m.group(1)].append((path, dest, int(m.group(2))))
for vid, items in sorted(jobs.items()):
    F = decode(f"{W}/videos/{vid}.mp4", {j for _, _, i in items for j in range(i - 3, i + 10) if j >= 0})
    G = {j: cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) for j, a in F.items()}
    for path, dest, i in items:
        ref = cv2.imread(path)
        hit = None
        for t in sorted(range(i - 2, i + 9), key=lambda t: abs(t - i)):
            if t in G and np.array_equal(G[t], ref[..., 1]) and np.array_equal(G.get(t - 1, G[t]), ref[..., 0]) \
                    and np.array_equal(G.get(t + 1, G[t]), ref[..., 2]):
                hit = t
                break
        assert hit is not None, os.path.basename(path)
        mix = np.dstack([F.get(hit + 1, F[hit])[..., 0], F[hit][..., 1], F.get(hit - 1, F[hit])[..., 2]])
        out = f"{W}/eval_mix" if dest == "eval" else f"{W}/dataset_mix/{dest}"
        cv2.imwrite(f"{out}/{os.path.basename(path)}", mix, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    print(vid, len(items), "ok", flush=True)
subprocess.run(f"cd {W} && tar cf dataset_mix.tar dataset_mix eval_mix", shell=True, check=True)
shutil.copyfile(f"{W}/dataset_mix.tar", f"{PERSISTENT}/pts_v9/dataset_mix.tar.tmp")
os.replace(f"{PERSISTENT}/pts_v9/dataset_mix.tar.tmp", f"{PERSISTENT}/pts_v9/dataset_mix.tar")
print("ALL DONE", flush=True)
