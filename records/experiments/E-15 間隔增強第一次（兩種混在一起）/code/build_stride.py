"""由原影片重抽 [t-s, t, t+s]（s=2,4）。以既有三幀圖逐像素核對影格：t 與 t±1 都要相同。
用法: python build_stride.py train|val 輸出目錄 [只跑的影片ID...]（在專案根目錄執行）"""
import glob, os, re, subprocess, sys, zlib
from collections import defaultdict
from multiprocessing import Pool

import cv2, numpy as np

SP, OUT = sys.argv[1:3]
ONLY = set(sys.argv[3:])
IMG = f"data/v13_pack/ds/images/{SP}"
Q = [cv2.IMWRITE_WEBP_QUALITY, 101]
W = 45


def video_path(v):
    if v == "T001":
        return "runpod_backup/videos_extra/T001.mp4"
    return next(f"videos/{f}" for f in os.listdir("videos") if f.startswith(v))


def save(stem, get, t):
    miss = 0
    for s in (2, 4):
        a, c = get(t - s), get(t + s)
        miss += (a is None) + (c is None)
        b = get(t)
        cv2.imwrite(f"{OUT}/s{s}/{stem}.webp", cv2.merge([b if a is None else a, b, b if c is None else c]), Q)
    return miss


def do_video(job):
    cv2.setNumThreads(1)
    v, its = job
    refs = {s: cv2.imread(f"{IMG}/{s}.webp") for s, _ in its}
    h, w = next(iter(refs.values())).shape[:2]
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "2", "-i", video_path(v), "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    want = {j for _, i in its for j in range(i - W, i + W + 1)}
    F, H, i = {}, {}, 0
    while i <= max(want) and len(b := p.stdout.read(w * h * 3)) == w * h * 3:
        if i in want:
            F[i] = cv2.imencode(".png", cv2.cvtColor(np.frombuffer(b, np.uint8).reshape(h, w, 3), cv2.COLOR_BGR2GRAY), [cv2.IMWRITE_PNG_COMPRESSION, 1])[1]
            H[i] = zlib.crc32(cv2.imdecode(F[i], 0))
        i += 1
    p.kill()
    get = lambda j: cv2.imdecode(F[j], 0) if j in F else None
    ok, bad, miss = 0, [], 0
    for s, i0 in its:
        c = [zlib.crc32(np.ascontiguousarray(refs[s][:, :, k])) for k in range(3)]
        hit = [j for j in range(i0 - W + 5, i0 + W - 4) if H.get(j) == c[1] and H.get(j - 1, c[1]) == c[0] and H.get(j + 1, c[1]) == c[2]]
        if len(hit) == 1:
            miss += save(s, get, hit[0]); ok += 1
        else:
            bad.append((s, len(hit)))
    return f"{v} ok={ok}/{len(its)} edge={miss} bad={bad[:3]}"


def do_folder(job):
    folder, its = job
    ok, bad, miss = 0, [], 0
    for s, i in its:
        pre = s.rsplit("_", 1)[0]
        get = lambda j: cv2.imread(f"{folder}/{pre}_{j:06d}.jpg", 0)
        r = cv2.imread(f"{IMG}/{s}.webp")
        if all(np.array_equal(r[:, :, k], x if (x := get(i + k - 1)) is not None else get(i)) for k in range(3)):
            miss += save(s, get, i); ok += 1
        else:
            bad.append(s)
    return f"{folder} ok={ok}/{len(its)} edge={miss} bad={bad[:3]}"


if __name__ == "__main__":
    for s in (2, 4):
        os.makedirs(f"{OUT}/s{s}", exist_ok=True)
    J = defaultdict(list)
    for f in sorted(glob.glob(f"{IMG}/*.webp")):
        s = os.path.basename(f)[:-5]
        J[re.match(r"online_videos_\d+|[A-Z]\d+", s).group()].append((s, int(s.rsplit("_", 1)[1])))
    J = {k: v for k, v in J.items() if not ONLY or k in ONLY}
    fold = {k: f"data/web/{k}" if k.startswith("online") else "hard/H01" for k in J if k.startswith("online") or k == "H01"}
    with Pool(5) as p:
        R = [p.apply_async(do_folder, ((fold[k], v),)) if k in fold else p.apply_async(do_video, ((k, v),)) for k, v in J.items()]
        for r in R:
            print(r.get(), flush=True)
    print("BUILD DONE")
