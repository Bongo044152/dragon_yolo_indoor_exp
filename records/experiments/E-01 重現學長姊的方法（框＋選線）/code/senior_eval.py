"""學長姊演算法（reference/seniors_app.py 原函式）接上我們用同一批訓練圖訓的框模型，在 val 上評分。

senior.csv：他們演算法的輸出線。oracle.csv：同一個框裡三條候選線中最接近標註的那條（偵測器的上限）。
他們的線沒有 p1/p2 之分，取兩種對應中較好的（對他們有利）。每段 val 前先跑 60 幀暖機。
"""
import os; WORK, PERSISTENT = os.environ["WORK"], os.environ["PERSISTENT"]  # 當時主機上的資料夾
import ast
import csv
import glob
import json
import re
import subprocess
import types
from collections import defaultdict

import cv2
import numpy as np
from ultralytics import YOLO

EV, B06 = f"{PERSISTENT}/pts_v9/val_eval6", f"{PERSISTENT}/pts_v9/b06_val"
WARM = 60

# 只取三個函式（不啟動 Flask、不載入他們的 best.pt）；唯一的改動是多記下每幀的 current_line
src = open(f"{WORK}/seniors_app.py", encoding="utf-8").read()
tree = ast.parse(src)
keep = ("extract_bbox_best_paddle", "get_line_darkness", "process_video_pixel_check")
code = "\n".join(ast.get_source_segment(src, n) for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in keep)
assert code.count("fan_history.append(current_line)") == 1
code = code.replace("fan_history.append(current_line)", "fan_history.append(current_line); LOG.append((current_line, bbox))")
FEED, LOG = [], []


class Cap:
    def __init__(self, _):
        self.it = iter(FEED)

    def isOpened(self):
        return True

    def get(self, _):
        return 0

    def read(self):
        f = next(self.it, None)
        return (False, None) if f is None else (True, f)

    def release(self):
        pass


class Writer:
    def __init__(self, *a):
        pass

    def write(self, _):
        pass

    def release(self):
        pass


shim = types.SimpleNamespace(**{k: getattr(cv2, k) for k in dir(cv2) if not k.startswith("__")})
shim.VideoCapture, shim.VideoWriter = Cap, Writer
shim.line, shim.addWeighted = lambda *a, **k: None, lambda f, *a, **k: f  # 畫圖不影響下一幀的判斷，關掉省時間
ns = {"cv2": shim, "np": np, "LOG": LOG}
exec(code, ns)

offsets = {}
for line in open(f"{WORK}/build.log"):
    m = re.match(r"(\w+): n=\d+ offsets=\{(-?\d+): (\d+)", line)
    if m:
        offsets[m[1]] = [int(x) for x in re.findall(r"(-?\d+): \d+", line.split("offsets=")[1])]

items = []  # (group, stem, jpg, pts)
for r in csv.DictReader(open(f"{EV}/meta.csv", encoding="utf-8")):
    s = r["stem"]
    items.append(({"rare150": "T001"}.get(r["subset"], r["subset"]), s, f"{EV}/{s}.jpg", f"{EV}/{s}.pts.txt"))
items += [("b06", f[len(B06) + 1:-8], f[:-8] + ".jpg", f) for f in sorted(glob.glob(f"{B06}/*.pts.txt"))]

videos = defaultdict(dict)  # vid -> 影片幀號 -> (group, stem, p1, p2)
frames = {}
for vid in sorted({re.match(r"(T001|[A-Z]\d{2})", s)[1] for _, s, _, _ in items}):
    mine = [x for x in items if x[1].startswith(vid)]
    idx = [int(x[1].rsplit("_", 1)[1]) for x in mine]
    meta = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                                               "-of", "json", f"{WORK}/videos/{vid}.mp4"]))["streams"][0]
    w, h = meta["width"], meta["height"]
    lo = {j for i in idx for j in range(i - WARM - 10, i + 11) if j >= 0}
    p = subprocess.Popen(["ffmpeg", "-v", "quiet", "-i", f"{WORK}/videos/{vid}.mp4", "-fps_mode", "passthrough", "-f", "rawvideo",
                          "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    got = {}
    for i in range(max(lo) + 1):
        b = p.stdout.read(w * h * 3)
        if len(b) < w * h * 3:
            break
        if i in lo:
            got[i] = np.frombuffer(b, np.uint8).reshape(h, w, 3)
    p.kill()
    frames[vid] = got
    worst = 0
    for (g, s, jpg, pts), i in zip(mine, idx):
        ref = cv2.imread(jpg)
        off = min(offsets[vid], key=lambda o: np.abs(cv2.resize(got[i + o], (320, 180)).astype(float) - cv2.resize(ref, (320, 180))).mean())
        worst = max(worst, np.abs(cv2.resize(got[i + off], (320, 180)).astype(float) - cv2.resize(ref, (320, 180))).mean())
        q = {int(l.split()[0]): np.array([float(l.split()[1]) * w, float(l.split()[2]) * h]) for l in open(pts).read().strip().splitlines()}
        videos[vid][i + off] = (g, s, q[0], q[1])
    print(vid, len(mine), "frame match worst MAD %.2f" % worst, flush=True)
    assert worst < 4


def errors(line, g1, g2):
    L = np.linalg.norm(g1 - g2)
    a, b = np.array(line[0], float), np.array(line[1], float)
    return min(((np.linalg.norm(x - g1) / L, np.linalg.norm(y - g2) / L) for x, y in ((a, b), (b, a))), key=max)


with open(f"{WORK}/out/senior.csv", "w") as fs, open(f"{WORK}/out/oracle.csv", "w") as fo:
    for f in (fs, fo):
        f.write("run,ep,imgsz,shift,group,stem,miss,e1,e2\n")
    for seed in (2, 3):
        for ep in range(86, 99, 2):
            run = f"senior_box_s{seed}"
            model = YOLO(f"{WORK}/runs/{run}/weights/epoch{ep}.pt")
            for vid, val in videos.items():
                want = sorted(val)
                segs = []
                for i in want:
                    if segs and i - segs[-1][1] <= WARM:
                        segs[-1][1] = i
                    else:
                        segs.append([i, i])
                for a, b in segs:
                    ids = [i for i in range(a - WARM, b + 1) if i in frames[vid]]
                    FEED[:] = [frames[vid][i] for i in ids]
                    LOG.clear()
                    ns["process_video_pixel_check"](model, None, None, max_keep=60, conf=0.05)
                    for i, (line, box) in zip(ids, LOG):
                        if i not in val:
                            continue
                        g, s, g1, g2 = val[i]
                        head = f"{run},{ep},640,0.0,{g},{s}"
                        if line is None:
                            fs.write(head + ",1,,\n")
                        else:
                            e1, e2 = errors(line, g1, g2)
                            fs.write(head + f",0,{e1:.5f},{e2:.5f}\n")
                        if box is None:
                            fo.write(head + ",1,,\n")
                        else:
                            x1, y1, x2, y2 = box
                            c = (((x1, y1), (x2, y2)), ((x2, y1), (x1, y2)), (((x1 + x2) / 2, y1), ((x1 + x2) / 2, y2)))
                            e1, e2 = min((errors(l, g1, g2) for l in c), key=max)
                            fo.write(head + f",0,{e1:.5f},{e2:.5f}\n")
            fs.flush()
            fo.flush()
            print(run, ep, flush=True)
print("ALL DONE", flush=True)
