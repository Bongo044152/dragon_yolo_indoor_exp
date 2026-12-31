"""兩個模型上下對照：漏抓的缺口用三次曲線補（同 gapfill_cubic.py，斜率取到第 2 近的可靠幀），再依速度平滑，疊殘影 25 幀。
只補前後都抓得到、長度 <=GAP 幀的缺口（曲線只在 1~8 幀測過）。補出來的幀畫空心點，字條標 CURVE（算不出斜率的標 LINE）；沒位置標 NO PADDLE，殘影照時間淡掉。
用法: python compare.py 影片 輸出(不含副檔名) 起 迄 上=預測.csv:模型 下=預測.csv:模型   （迄不含；座標以 1920 寬計）
名稱結尾是 +fix 時，先用 rescue.reject 丟掉飛掉的幀再補。"""
import csv, os, subprocess, sys
import cv2, numpy as np
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D + "/../smooth")
from smooth import smooth
CONF, GAP, TRAIL, W, H, BAR = .25, 8, 25, 1280, 720, 44
SIDE = os.environ.get("SIDE") == "1"      # 1＝左右並排，預設上下


def load(f, m, a, b):
    P = np.full((b - a, 4), np.nan); C = np.zeros(b - a)
    for r in csv.DictReader(open(f)):
        i = int(r["frame"]) - a
        if r["model"] == m and r.get("stride", "1") == "1" and 0 <= i < b - a and r["p1x"] and float(r["conf"]) >= CONF: P[i] = [float(r[c]) for c in ("p1x", "p1y", "p2x", "p2y")]; C[i] = float(r["conf"])
    return P, C


def slope(P, ok, i, s, m=2, win=6):
    """缺口邊 i 往外（s=-1 左、+1 右）的每幀位移：取 win 幀內第 m 近、抓得到的幀，旁邊也有漏抓時跳過去。"""
    c = [j for j in range(i + s, i + s * (win + 1), s) if 0 <= j < len(P) and ok[j]][:m]
    return (P[c[-1]] - P[i]) / (c[-1] - i) if c else None


def curve(P):
    """三次 Hermite 補缺口。回傳補好的軌跡、每幀怎麼來的（0 模型、1 曲線、2 直線＝算不出斜率）、每個缺口 (起, 長, 補法)。"""
    Q, ok, S = P.copy(), ~np.isnan(P[:, 0]), []; how = np.zeros(len(P), int); m = np.flatnonzero(~ok)
    for g in np.split(m, np.flatnonzero(np.diff(m) > 1) + 1) if len(m) else []:
        i, n = int(g[0]), len(g); z = 0
        if n <= GAP and i > 0 and i + n < len(P):
            a, b, t = i - 1, i + n, n + 1; va, vb = slope(P, ok, a, -1), slope(P, ok, b, 1); u = (np.arange(1, t) / t)[:, None]; z = 2 if va is None or vb is None else 1
            Q[g] = (1 - u) * P[a] + u * P[b] if z == 2 else (2*u**3 - 3*u**2 + 1) * P[a] + (u**3 - 2*u**2 + u) * va * t + (3*u**2 - 2*u**3) * P[b] + (u**3 - u**2) * vb * t
        how[g] = z; S.append((i, n, z))
    return Q, how, S


def panel(im, name, t, a, P, new):
    im = im.copy(); old = [j for j in range(max(0, t - TRAIL + 1), t + 1) if not np.isnan(P[j, 0])]
    if old:
        k = np.zeros((H, W), np.uint8)
        for j in old: cv2.line(k, *(tuple(map(int, P[j, c:c + 2] * W / 1920)) for c in (0, 2)), int(255 * (TRAIL - t + j) / TRAIL), 3, cv2.LINE_AA)
        al = (k.astype(np.float32) / 255)[..., None]; im = (im * (1 - al) + np.array([0, 255, 255], np.float32) * al).astype(np.uint8)
    none = np.isnan(P[t, 0])
    if not none:
        for c, col in ((0, (0, 0, 255)), (2, (255, 0, 0))): cv2.circle(im, tuple(map(int, P[t, c:c + 2] * W / 1920)), 9 if new[t] else 7, col, 2 if new[t] else -1, cv2.LINE_AA)
    bar = np.zeros((BAR, W, 3), np.uint8); cv2.putText(bar, name, (14, 32), 0, 1, (255, 255, 255), 2, cv2.LINE_AA); cv2.putText(bar, f"F {a + t}", (W - 170, 32), 0, .9, (200, 200, 200), 2, cv2.LINE_AA)
    if none or new[t]: cv2.putText(bar, "NO PADDLE" if none else ("", "CURVE", "LINE")[new[t]], (W // 2 - 90, 32), 0, 1, (80, 80, 255) if none else (0, 165, 255), 2, cv2.LINE_AA)
    return np.vstack([bar, im])


if __name__ == "__main__":
    src, out, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); V = []; cv2.setNumThreads(2)
    f = csv.writer(open(out + ".csv", "w", newline="")); f.writerow("model,frame,src,p1x,p1y,p2x,p2y".split(","))
    for z in sys.argv[5:7]:
        n, p = z.split("=", 1); p, m = p.rsplit(":", 1); P, C = load(p, m, a, b); bad = []
        if n.endswith("+fix"): from rescue import reject; P, bad = reject(P, C)
        Q, new, S = curve(P); Q = smooth(Q)[0]; V.append((n, Q, new)); print(n, "當成飛掉而丟掉的幀", [a + i for i in bad])
        print(f"{n}: {b - a} 幀，漏抓 {int(np.isnan(P[:, 0]).sum())}，曲線補 {int((new == 1).sum())}、直線補 {int((new == 2).sum())}，仍沒有 {int(np.isnan(Q[:, 0]).sum())}；缺口（起始幀, 長度, 1 曲線 2 直線 0 沒補）", [(a + i, k, z) for i, k, z in S])
        for t in range(b - a): f.writerow([n, a + t, "none" if np.isnan(Q[t, 0]) else ("model", "curve", "line")[new[t]], *("" if np.isnan(x) else f"{x:.1f}" for x in Q[t])])
    fps = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate", "-of", "csv=p=0", src], text=True).strip().strip(",")
    d = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "6", "-i", src, "-fps_mode", "passthrough", "-vf", f"select=between(n\\,{a}\\,{b - 1}),scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    e = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{2 * W}x{H + BAR}" if SIDE else f"{W}x{2 * (H + BAR)}", "-r", fps, "-i", "-", "-threads", "6", "-vf", "scale=out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,format=yuv420p,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv",
                          "-c:v", "libx264", "-crf", "20", "-preset", "medium", "-movflags", "+faststart", out + ".mp4"], stdin=subprocess.PIPE)
    for t in range(b - a):
        x = d.stdout.read(W * H * 3); assert len(x) == W * H * 3, t; im = np.frombuffer(x, np.uint8).reshape(H, W, 3)
        e.stdin.write((np.hstack if SIDE else np.vstack)([panel(im, n, t, a, Q, new) for n, Q, new in V]).tobytes())
    d.kill(); e.stdin.close(); assert e.wait() == 0
