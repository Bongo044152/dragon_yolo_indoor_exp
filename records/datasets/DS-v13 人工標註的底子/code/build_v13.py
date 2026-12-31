"""v13 = v12 + 網路影片 3、5 新標註（原本不在 v12 的幀）+ 網路影片 4、6、7 的標註。可重複執行。"""
import glob, math, os, shutil

import cv2

V12, OUT, PAD = "data/v12", "data/v13", 0.15

shutil.rmtree(OUT, ignore_errors=True)
shutil.copytree(V12, OUT, copy_function=os.link, ignore=shutil.ignore_patterns("*.cache"))
used = {os.path.basename(f)[:-4] for f in glob.glob(f"{OUT}/dataset/images/*/*.png")}
for i in (3, 4, 5, 6, 7):
    d, n, lost = f"data/web/online_videos_{i}", 0, 0
    for pts in sorted(glob.glob(f"{d}/*.pts.txt")):
        stem = os.path.basename(pts)[:-8]
        if stem in used:
            continue
        prefix, num = stem.rsplit("_", 1)
        fr = [cv2.imread(f"{d}/{prefix}_{int(num)+k:06d}.jpg", cv2.IMREAD_GRAYSCALE) for k in (-1, 0, 1)]
        lost += fr[0] is None or fr[2] is None
        fr = [fr[1] if g is None else g for g in fr]
        h, w = fr[1].shape
        p = {int(l.split()[0]): (float(l.split()[1]), float(l.split()[2])) for l in open(pts).read().split("\n") if l.strip()}
        (x0, y0), (x1, y1) = p[0], p[1]
        L = math.hypot((x1 - x0) * w, (y1 - y0) * h)
        mx, my = PAD * L / w, PAD * L / h
        bx0, bx1 = max(0, min(x0, x1) - mx), min(1, max(x0, x1) + mx)
        by0, by1 = max(0, min(y0, y1) - my), min(1, max(y0, y1) + my)
        cv2.imwrite(f"{OUT}/dataset/images/train/{stem}.png", cv2.merge(fr), [cv2.IMWRITE_PNG_COMPRESSION, 1])
        open(f"{OUT}/dataset/labels/train/{stem}.txt", "w").write(
            f"0 {(bx0+bx1)/2:.6f} {(by0+by1)/2:.6f} {bx1-bx0:.6f} {by1-by0:.6f} {x0:.6f} {y0:.6f} 2 {x1:.6f} {y1:.6f} 2\n")
        n += 1
    print(f"online_videos_{i}: added {n}, missing neighbor {lost}")
for s in ("train", "val"):
    print(s, len(glob.glob(f"{OUT}/dataset/images/{s}/*.png")), len(glob.glob(f"{OUT}/dataset/labels/{s}/*.txt")))
