"""影片 → 殘影影片與軌跡 csv。用法: python tools/run.py infer 權重名稱 影片 輸出路徑(不含副檔名) [--start 起始幀] [--count 幀數]

--smooth speed 依槳尖速度平滑（預設）、sg11 固定 11 幀（快划會過度平滑，見 E-30）、none 不平滑
--fill   auto 撿回低信心、補線、搬位置（預設）、curve 補線改用三次曲線（最長 8 幀，見 E-32）、none 不補

csv：p1x..p2y 是模型原始輸出（信心 <0.25 留空），*_final 是最後畫的位置，src 是來源代號（見 postprocess.py）。
殘影 25 幀、越舊越淡；沒有位置的幀不畫點，殘影照時間淡掉。需要後一幀，只能離線跑。"""
import argparse
import csv
import os
import subprocess
from typing import Any

import numpy as np

from postprocess import CONF, LOW, REACH, fill, gaps, hold, smooth
from utils import models
from utils.preview import dots, trail
from utils.video import frames, probe, triples

TRAIL, BATCH, HOLD_W, LONG = 25, 8, 960, 2000  # LONG：缺口超過這個長度當作沒有槳


def detect(weights: str, src: str, w: int, h: int, start: int, count: int) -> np.ndarray:
    """每一幀一列：信心、p1x、p1y、p2x、p2y；沒抓到是 0 和空值。"""
    from ultralytics import YOLO
    model = YOLO(weights)
    out: list[list[float]] = []
    batch: list[np.ndarray] = []

    def flush() -> None:
        if batch:
            for r in model(batch, imgsz=960, conf=LOW, max_det=1, verbose=False):
                out.append([float(r.boxes.conf[0]), *r.keypoints.xy[0].cpu().numpy().ravel().tolist()] if len(r.boxes) else [0] + [np.nan] * 4)
            batch.clear()

    for x in triples(src, w, h, start, count):
        batch.append(x)
        if len(batch) == BATCH:
            flush()
    flush()
    return np.array(out, float)


def hold_gaps(q: np.ndarray, src: str, w: int, h: int, start: int) -> tuple[np.ndarray, np.ndarray]:
    """只讀缺口附近的畫面，一段一段搬。"""
    out, tag = q.copy(), np.zeros(len(q), int)
    todo = [(max(0, int(g[0]) - REACH), min(len(q), int(g[-1]) + 1 + REACH), g) for g in gaps(q[:, 0] >= CONF) if len(g) <= LONG]
    buf: dict[int, list[np.ndarray]] = {k: [] for k in range(len(todo))}
    if not todo:
        return out, tag
    for i, im in frames(src, w, h, start, todo[-1][1], HOLD_W):
        for k in list(buf):
            a, b, g = todo[k]
            if a <= i - start < b:
                buf[k].append(im)
            if i - start == b - 1:
                r, z = hold(q[a:b], buf.pop(k), HOLD_W / w)
                out[g], tag[g] = r[g - a], z[g - a]
    return out, tag


def finalize(q0: np.ndarray, src: str, w: int, h: int, start: int, how: str = "auto", even: str = "speed") -> tuple[np.ndarray, np.ndarray]:
    """模型輸出 → 最後畫的位置與來源。"""
    if how == "none":
        q, tag = q0, np.where(q0[:, 0] >= CONF, 0, -1)
    else:
        q, tag = fill(q0, how == "curve")
        q, z = hold_gaps(q, src, w, h, start)
        tag = np.where(z == 3, 3, tag)
    P = np.where(q[:, :1] >= CONF, q[:, 1:], np.nan)
    return P if even == "none" else smooth(P, even == "sg11"), tag


def options(ap: argparse.ArgumentParser) -> None:
    """infer 與 video 共用的選項。"""
    ap.add_argument("--smooth", choices=("speed", "sg11", "none"), default="speed")
    ap.add_argument("--fill", choices=("auto", "curve", "none"), default="auto")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=10 ** 9)


def encoder(out: str, w: int, h: int, s: dict[str, Any]) -> subprocess.Popen:
    """寫影片的 ffmpeg，把 bgr24 畫面寫進它的 stdin。影格率與色彩標籤照來源 s。"""
    keys = (("colorspace", "color_space"), ("color_primaries", "color_primaries"), ("color_trc", "color_transfer"))
    tags = ":".join([f"{k}={s[v]}" for k, v in keys if v in s] + ["range=tv"])
    vf = f"scale=out_color_matrix=bt601:flags=accurate_rnd+full_chroma_int,format=yuv420p,setparams={tags}"
    return subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", s["avg_frame_rate"], "-i", "-", "-vf", vf,
                             "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-movflags", "+faststart", out], stdin=subprocess.PIPE)


def draw(im: np.ndarray, P: np.ndarray, t: int) -> None:
    """在第 t 幀的畫面上畫殘影與兩端點。"""
    old = [(t - j, P[j]) for j in range(max(0, t - TRAIL + 1), t + 1) if not np.isnan(P[j, 0])]
    if old:
        trail(im, old, TRAIL)
    if not np.isnan(P[t, 0]):
        dots(im, P[t])


def render(src: str, out: str, s: dict[str, Any], P: np.ndarray, start: int) -> None:
    w, h = s["width"], s["height"]
    enc = encoder(out, w, h, s)
    for i, im in frames(src, w, h, start, len(P)):
        draw(im, P, i - start)
        enc.stdin.write(im.tobytes())
    enc.stdin.close()
    assert enc.wait() == 0


def write_csv(path: str, q0: np.ndarray, P: np.ndarray, tag: np.ndarray, start: int, fps: float) -> None:
    cell = lambda v, ok: [f"{x:.1f}" if ok else "" for x in v]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        f = csv.writer(fh)
        f.writerow("frame time_s detected conf p1x p1y p2x p2y p1x_final p1y_final p2x_final p2y_final src".split())
        for k in range(len(q0)):
            ok = q0[k, 0] >= CONF
            f.writerow([start + k, f"{(start + k) / fps:.3f}", int(ok), f"{q0[k, 0]:.3f}" if q0[k, 0] > 0 else "", *cell(q0[k, 1:], ok), *cell(P[k], not np.isnan(P[k, 0])), tag[k]])


def run(weights: str, video: str, out: str, start: int = 0, count: int = 10 ** 9, how: str = "auto", even: str = "speed") -> None:
    """一個模型、一支影片：寫出 <out>.mp4 與 <out>.csv。"""
    s = probe(video)
    w, h = s["width"], s["height"]
    fn, fd = map(int, s["avg_frame_rate"].split("/"))
    q0 = detect(weights, video, w, h, start, count)
    P, tag = finalize(q0, video, w, h, start, how, even)
    write_csv(out + ".csv", q0, P, tag, start, fn / fd)
    render(video, out + ".mp4", s, P, start)
    n = lambda k: int((tag == k).sum())
    print(f"完成 {len(q0)} 幀：模型漏 {int((q0[:, 0] < CONF).sum())}，撿回 {n(1)}、補線 {n(2)}、搬位置 {n(3)}，仍沒有 {int(np.isnan(P[:, 0]).sum())}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("video")
    ap.add_argument("out")
    options(ap)
    a = ap.parse_args()
    run(models.weights(os.environ["DB_DATA"], a.weights), a.video, a.out, a.start, a.count, a.fill, a.smooth)
