"""讀影片。一律依解碼順序數幀：影格率不固定，不能用秒數跳。"""
import json
import subprocess
from collections.abc import Iterator
from typing import Any

import cv2
import numpy as np


def probe(src: str) -> dict[str, Any]:
    """寬、高（已算進旋轉）、影格率、色彩標籤。"""
    fields = "stream=width,height,avg_frame_rate,color_space,color_primaries,color_transfer:stream_side_data=rotation"
    s = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", fields, "-of", "json", src]))["streams"][0]
    if any(abs(int(d.get("rotation", 0))) % 180 == 90 for d in s.get("side_data_list", [])):
        s["width"], s["height"] = s["height"], s["width"]
    return s


def frames(src: str, w: int, h: int, start: int = 0, count: int = 10 ** 9, gray: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """逐幀產生 (幀號, 畫面)。gray = 縮小後的寬，回傳灰階。"""
    vf: list[str] = []
    W, H, c = w, h, 3
    if gray:
        W, H, c = gray, round(h * gray / w), 1
        vf = ["-vf", f"scale={W}:{H}"]
    p = subprocess.Popen(["ffmpeg", "-v", "quiet", "-i", src, "-fps_mode", "passthrough", *vf, "-f", "rawvideo", "-pix_fmt", "bgr24" if c == 3 else "gray", "-"], stdout=subprocess.PIPE)
    try:
        for i in range(start + count):
            b = p.stdout.read(W * H * c)
            if len(b) < W * H * c:
                return
            if i >= start:
                yield i, np.frombuffer(b, np.uint8).reshape((H, W, 3) if c == 3 else (H, W)).copy()
    finally:
        p.kill()
        p.wait()


def triples(src: str, w: int, h: int, start: int = 0, count: int = 10 ** 9) -> Iterator[np.ndarray]:
    """模型的輸入：前一幀、當前、後一幀的灰階疊成三個通道；頭尾缺的用自己補。"""
    g: list[np.ndarray] = []
    n, first = 0, max(start - 1, 0)
    for i, im in frames(src, w, h, first, count + 1 + start - first):
        g.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
        if i == start == 0:
            g.insert(0, g[0])
        if len(g) == 3:
            yield cv2.merge(g)
            n += 1
            g.pop(0)
    if n < count and len(g) == 2:
        yield cv2.merge([g[0], g[1], g[1]])
