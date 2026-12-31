"""在筆電建 m05/m15/m30：影像 = v13（v12 + extra），框由兩端點外擴 PAD×槳長重算。"""
import glob
import math
import os

import cv2

ROOT = os.environ["YOLO_EXP"]
SRC = [ROOT + r"\data\v12\dataset", ROOT + r"\data\v13_extra"]
size, worst = {}, 0.0
for tag, pad in (("m05", 0.05), ("m15", 0.15), ("m30", 0.30)):
    out = ROOT + "\\data\\" + tag
    for split in ("train", "val"):
        os.makedirs(f"{out}\\images\\{split}", exist_ok=True)
        os.makedirs(f"{out}\\labels\\{split}", exist_ok=True)
        for src in SRC:
            for f in glob.glob(f"{src}\\images\\{split}\\*.png"):
                name = os.path.basename(f)
                dst = f"{out}\\images\\{split}\\{name}"
                if not os.path.exists(dst):
                    os.link(f, dst)
                if name not in size:
                    size[name] = cv2.imread(f, cv2.IMREAD_GRAYSCALE).shape
                h, w = size[name]
                old = open(f"{src}\\labels\\{split}\\{name[:-4]}.txt").read().split()
                x0, y0, x1, y1 = (float(old[i]) for i in (5, 6, 8, 9))
                L = math.hypot((x1 - x0) * w, (y1 - y0) * h)
                mx, my = pad * L / w, pad * L / h
                bx0, bx1 = max(0, min(x0, x1) - mx), min(1, max(x0, x1) + mx)
                by0, by1 = max(0, min(y0, y1) - my), min(1, max(y0, y1) + my)
                box = ((bx0 + bx1) / 2, (by0 + by1) / 2, bx1 - bx0, by1 - by0)
                if tag == "m15":  # 檢查：重算要和原本 15% 的框一致
                    worst = max(worst, max(abs(a - float(b)) for a, b in zip(box, old[1:5])))
                open(f"{out}\\labels\\{split}\\{name[:-4]}.txt", "w").write(
                    "0 " + " ".join(f"{v:.6f}" for v in box) + " " + " ".join(old[5:]) + "\n")
        print(tag, split, len(glob.glob(f"{out}\\images\\{split}\\*.png")))
    open(out + r"\data_sigma.yaml", "w").write(
        f"path: {out}\nkpt_shape: [2, 3]\nflip_idx: [0, 1]\nnames:\n  0: paddle\n"
        "train: images/train\nval: images/val\nkpt_oks_sigmas: [0.05, 0.05]\n")
print("m15 recompute max diff", worst)
