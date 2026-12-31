"""因果測試：把 L005 桌上條紋抹平（或抹平別處當對照），看漏抓是否消失。背景 = 該段前後 2 秒的中位數，以相位相關對齊每一幀（鏡頭會微晃）。
用法: python stripe_test.py L005.mp4 輸出目錄。影格號一律用解碼順序計數（不可用 -ss，影格率不固定）。
條件：orig、stripe（條紋）、ctrl（正上方同面積白板）、monitor（旁邊黑螢幕）、sham（流程相同但填回原背景）、all（條紋與螢幕都抹平）。"""
import subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np
V, O = sys.argv[1:3]; ONLY = sys.argv[3].split(",") if len(sys.argv) > 3 else None; W, H = 1920, 1080; SEG = ((632, 652), (786, 806), (948, 960), (1385, 1393), (1666, 1678)); cv2.setNumThreads(2)
P = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "5", "-i", V, "-vf", "select='" + "+".join(f"between(n,{a-60},{b+60})" for a, b in SEG) + f"',scale={W}:{H}", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
mv = lambda x, d: cv2.warpAffine(x.astype(np.float32), np.float32([[1, 0, d[0]], [0, 1, d[1]]]), (W, H), borderMode=cv2.BORDER_REPLICATE)
T, Y = np.s_[60:200, 1150:1800], np.s_[400:580, 820:1170]; hw = cv2.createHanningWindow((650, 140), cv2.CV_32F)
for a, b in SEG:
    s, n = a - 60, b - a + 121; I = np.frombuffer(P.stdout.read(n * W * H), np.uint8).reshape(n, H, W); ref = I[60].astype(np.float32); sh = [cv2.phaseCorrelate(ref[T], x[T].astype(np.float32), hw)[0] for x in I]; print(a, "晃動 px", np.ptp(np.array(sh), 0).round(2), flush=True)
    B = ref.copy(); B[Y] = np.median([mv(I[i], (-sh[i][0], -sh[i][1]))[Y] for i in range(0, n, 4)], 0)
    def flat(x0, y0, x1, y1):
        t = np.linspace(0, 1, y1 - y0)[:, None]; N = B.copy(); N[y0:y1, x0:x1] = np.median(B[y0 - 10:y0 - 2, x0:x1]) * (1 - t) + np.median(B[y1 + 2:y1 + 10, x0:x1]) * t; m = np.zeros((H, W), np.float32); m[y0:y1, x0:x1] = 1; return N, cv2.GaussianBlur(m, (0, 0), 2)
    C = dict(stripe=flat(926, 478, 1150, 534), ctrl=flat(926, 418, 1150, 474), monitor=flat(840, 430, 922, 550)); C["sham"] = (B, C["stripe"][1]); C["all"] = (np.where(C["monitor"][1] > C["stripe"][1], C["monitor"][0], C["stripe"][0]), np.maximum(C["monitor"][1], C["stripe"][1]))
    def comp(f, k):
        x, d = I[f - s].astype(np.float32), sh[f - s]; N, m, b0 = mv(C[k][0], d), mv(C[k][1], d), mv(B, d); q = cv2.GaussianBlur(np.abs(x - b0), (0, 0), 1.5); al = cv2.GaussianBlur(np.clip((q - 12) / 14, 0, 1), (0, 0), 1); return x + (N - x) * m * (1 - al)
    def out(f):
        for k in ONLY or ("orig", *C): cv2.imwrite(f"{O}/{k}_{f:04d}.jpg", cv2.merge([I[g - s] if k == "orig" else np.clip(comp(g, k), 0, 255).astype(np.uint8) for g in (f - 1, f, f + 1)]), [1, 96])
    with ThreadPoolExecutor(4) as X: list(X.map(out, range(a, b + 1)))
