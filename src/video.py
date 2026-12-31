"""殘影影片。一個模型就是單純推論，兩個模型就並排比較。

  python tools/run.py video 模型 影片           原解析度，另附軌跡 csv
  python tools/run.py video A B 影片            並排；--layout lr 左右（預設）、tb 上下
  --smooth sg11                                 固定 11 幀平滑；預設依速度，none 不平滑
  --fill curve                                  缺口用三次曲線補；預設撿回、補線、搬位置，none 不補
  --start 起始幀 --count 幀數                    只跑一段
用了非預設的選項，檔名會帶上，不會蓋掉別的版本。
存到資料區 videos/；有選手的臉，不進 git、不公開。要自己指定輸出位置用 run.py infer。"""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np

from infer import detect, draw, encoder, finalize, options, run
from utils import models, preview
from utils.video import frames, probe

DATA = os.environ["DB_DATA"]
WIDE = 1280  # 每一邊最寬


def suffix(a: argparse.Namespace) -> str:
    """非預設的選項寫進檔名；片段是「起始幀+幀數」。"""
    s = "" if a.smooth == "speed" else "_raw" if a.smooth == "none" else "_sg11"
    s += {"auto": "", "curve": "_curve", "none": "_nofill"}[a.fill]
    return s + (f"_{a.start}+{a.count}" if a.start or a.count < 10 ** 9 else "")


def alone(name: str, a: argparse.Namespace) -> None:
    out = f"{DATA}/videos/{Path(a.video).stem}_{name}{suffix(a)}"
    run(models.weights(DATA, name), a.video, out, a.start, a.count, a.fill, a.smooth)
    print(f"{out}.mp4")


def beside(names: list[str], a: argparse.Namespace) -> None:
    s = probe(a.video)
    w, h = s["width"], s["height"]
    P = []
    for name in names:
        q = detect(models.weights(DATA, name), a.video, w, h, a.start, a.count)
        P.append(finalize(q, a.video, w, h, a.start, a.fill, a.smooth)[0])
        print(f"{name}：{len(q)} 幀，最後沒有位置的 {int(np.isnan(P[-1][:, 0]).sum())}", flush=True)
    k = min(1, WIDE / w)
    W, H = int(w * k) // 2 * 2, int(h * k) // 2 * 2
    out = Path(DATA, "videos", f"{Path(a.video).stem}_{names[0]}_vs_{names[1]}_{a.layout}{suffix(a)}.mp4")
    size = (W * 2, H) if a.layout == "lr" else (W, H * 2)
    enc = encoder(str(out), *size, s)
    for i, im in frames(a.video, w, h, a.start, len(P[0])):
        side = []
        for name, p in zip(names, P):
            x = im.copy()
            draw(x, p, i - a.start)
            x = cv2.resize(x, (W, H), interpolation=cv2.INTER_AREA)
            preview.text(x, name, 1.0)
            side.append(x)
        enc.stdin.write((np.hstack if a.layout == "lr" else np.vstack)(side).tobytes())
    enc.stdin.close()
    assert enc.wait() == 0
    print(out.as_posix())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="+", metavar="模型", help="一個或兩個，最後面接影片")
    ap.add_argument("video", metavar="影片")
    ap.add_argument("--layout", choices=("lr", "tb"), default="lr")
    options(ap)
    a = ap.parse_args()
    if len(a.names) > 2:
        ap.error("最多兩個模型")
    if not os.path.isfile(a.video):
        ap.error(f"找不到影片 {a.video}")
    os.makedirs(f"{DATA}/videos", exist_ok=True)
    alone(a.names[0], a) if len(a.names) == 1 else beside(a.names, a)
