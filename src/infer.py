"""影片 → 殘影影片與軌跡 csv。用法: python tools/run.py infer 權重名稱 影片 輸出路徑(不含副檔名) [--start 起始幀] [--count 幀數]

csv：p1x..p2y 是模型原始輸出（信心 <0.25 留空），*_final 是最後畫的位置，src 是來源代號（見 postprocess.py）。
殘影 25 幀、越舊越淡；沒有位置的幀不畫點，殘影照時間淡掉。需要後一幀，只能離線跑。"""
import argparse
import csv
import json
import os
import subprocess

import cv2
import numpy as np

from postprocess import CONF, LOW, REACH, fill, gaps, hold, smooth

TRAIL, BATCH, HOLD_W, LONG = 25, 8, 960, 2000  # LONG：缺口超過這個長度當作沒有槳


def probe(src):
    fields = "stream=width,height,avg_frame_rate,color_space,color_primaries,color_transfer:stream_side_data=rotation"
    s = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", fields, "-of", "json", src]))["streams"][0]
    if any(abs(int(d.get("rotation", 0))) % 180 == 90 for d in s.get("side_data_list", [])):
        s["width"], s["height"] = s["height"], s["width"]
    return s


def frames(src, w, h, start=0, count=10 ** 9, gray=None):
    """依解碼順序數幀（影格率不固定，不能用秒數跳）。gray = 縮小後的寬，回傳灰階。"""
    vf, W, H, c = [], w, h, 3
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


def detect(weights, src, w, h, start, count):
    """第 t 幀的輸入是前一幀、當前、後一幀的灰階；頭尾缺的用自己補。"""
    from ultralytics import YOLO
    model, out, batch, g = YOLO(weights), [], [], []

    def flush():
        if batch:
            for r in model(batch, imgsz=960, conf=LOW, max_det=1, verbose=False):
                out.append([float(r.boxes.conf[0]), *r.keypoints.xy[0].cpu().numpy().ravel().tolist()] if len(r.boxes) else [0] + [np.nan] * 4)
            batch.clear()

    first = max(start - 1, 0)
    for i, im in frames(src, w, h, first, count + 1 + start - first):
        g.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
        if i == 0:
            g.insert(0, g[0])
        if len(g) == 3:
            batch.append(cv2.merge(g))
            g.pop(0)
            if len(batch) == BATCH:
                flush()
    flush()
    if len(out) < count and len(g) == 2:
        batch.append(cv2.merge([g[0], g[1], g[1]]))
        flush()
    return np.array(out, float)


def hold_gaps(q, src, w, h, start):
    """只讀缺口附近的畫面，一段一段搬。"""
    out, tag = q.copy(), np.zeros(len(q), int)
    todo = [(max(0, g[0] - REACH), min(len(q), g[-1] + 1 + REACH), g) for g in gaps(q[:, 0] >= CONF) if len(g) <= LONG]
    buf = {k: [] for k in range(len(todo))}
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


def finalize(q0, src, w, h, start):
    """模型輸出 → 最後畫的位置與來源。"""
    q, tag = fill(q0)
    q, z = hold_gaps(q, src, w, h, start)
    P = np.where(q[:, :1] >= CONF, q[:, 1:], np.nan)
    return smooth(P), np.where(z == 3, 3, tag)


def draw(im, old):
    """old：[(幾幀前, 四個座標)]，由舊到新。"""
    h, w = im.shape[:2]
    p = np.array([q for _, q in old]).reshape(-1, 2)
    x0, y0 = np.clip(p.min(0).astype(int) - 8, 0, [w - 1, h - 1])
    x1, y1 = np.clip(p.max(0).astype(int) + 8, 1, [w, h])
    if x1 <= x0 or y1 <= y0:
        return
    k = np.zeros((y1 - y0, x1 - x0), np.uint8)
    for age, q in old:
        cv2.line(k, (int(q[0] - x0), int(q[1] - y0)), (int(q[2] - x0), int(q[3] - y0)), int(255 * (TRAIL - age) / TRAIL), 3, cv2.LINE_AA)
    al = (k.astype(np.float32) / 255)[..., None]
    im[y0:y1, x0:x1] = (im[y0:y1, x0:x1] * (1 - al) + np.array([0, 255, 255], np.float32) * al).astype(np.uint8)


def render(src, out, s, P, start):
    w, h = s["width"], s["height"]
    keys = (("colorspace", "color_space"), ("color_primaries", "color_primaries"), ("color_trc", "color_transfer"))
    tags = ":".join([f"{k}={s[v]}" for k, v in keys if v in s] + ["range=tv"])
    vf = f"scale=out_color_matrix=bt601:flags=accurate_rnd+full_chroma_int,format=yuv420p,setparams={tags}"
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", s["avg_frame_rate"], "-i", "-", "-vf", vf,
                            "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    for i, im in frames(src, w, h, start, len(P)):
        t = i - start
        old = [(t - j, P[j]) for j in range(max(0, t - TRAIL + 1), t + 1) if not np.isnan(P[j, 0])]
        if old:
            draw(im, old)
        if not np.isnan(P[t, 0]):
            for k, c in ((0, (0, 0, 255)), (2, (255, 0, 0))):  # 紅 = 握把端，藍 = 槳尖
                cv2.circle(im, (int(P[t, k]), int(P[t, k + 1])), 7, c, -1)
        enc.stdin.write(im.tobytes())
    enc.stdin.close()
    assert enc.wait() == 0


def write_csv(path, q0, P, tag, start, fps):
    cell = lambda v, ok: [f"{x:.1f}" if ok else "" for x in v]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        f = csv.writer(fh)
        f.writerow("frame time_s detected conf p1x p1y p2x p2y p1x_final p1y_final p2x_final p2y_final src".split())
        for k in range(len(q0)):
            ok = q0[k, 0] >= CONF
            f.writerow([start + k, f"{(start + k) / fps:.3f}", int(ok), f"{q0[k, 0]:.3f}" if q0[k, 0] > 0 else "", *cell(q0[k, 1:], ok), *cell(P[k], not np.isnan(P[k, 0])), tag[k]])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=10 ** 9)
    a = ap.parse_args()
    weights = a.weights if a.weights.endswith(".pt") else f"{os.environ['DB_DATA']}/weights/{a.weights}.pt"
    s = probe(a.video)
    w, h = s["width"], s["height"]
    fn, fd = map(int, s["avg_frame_rate"].split("/"))
    q0 = detect(weights, a.video, w, h, a.start, a.count)
    P, tag = finalize(q0, a.video, w, h, a.start)
    write_csv(a.out + ".csv", q0, P, tag, a.start, fn / fd)
    render(a.video, a.out + ".mp4", s, P, a.start)
    n = lambda k: int((tag == k).sum())
    print(f"完成 {len(q0)} 幀：模型漏 {int((q0[:, 0] < CONF).sum())}，撿回 {n(1)}、補線 {n(2)}、搬位置 {n(3)}，仍沒有 {int(np.isnan(P[:, 0]).sum())}")
