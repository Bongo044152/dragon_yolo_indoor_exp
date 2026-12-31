"""挑 600 張「短又在動」的自動標註並從影片抽三幀灰階（同 build.py 的縮法與 JPEG 設定）。每支最多 90 張、同支至少隔 2 筆，避開考題前後 12 幀；槳端每幀至少移動 3% 槳長。
用法: python short_move.py 輸出目錄"""
import collections, csv, glob, os, re, subprocess, sys, cv2, numpy as np
cv2.setNumThreads(1); O = sys.argv[1]; N, CAP = 600, 90; ex = collections.defaultdict(list)
for r in csv.DictReader(open("report/val_full/labels_706.csv")): m = re.match(r"(.+?)(?:_hard)?_(\d+)$", r["stem"]); ex[m[1]].append(int(m[2]))
P = collections.defaultdict(list); TR = {}
def mv(v, t):                                                        # t-2 到 t+2 每幀平均移動量 ÷ 全長
    if v not in TR: z = np.load(f"report/auto/trk/{v}.npz"); q = z["q"]; TR[v] = ({int(a): i for i, a in enumerate(z["t"])}, q, z["kind"], np.nanpercentile(np.hypot(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])[z["kind"] > 0], 90))
    ix, q, k, L = TR[v]; i = [ix.get(t + d) for d in (-2, 0, 2)]
    if None in i or min(k[j] for j in i) == 0: return 0
    d = q[i[2]] - q[i[0]]; return max(np.hypot(*d[:2]), np.hypot(*d[2:])) / L / 4
def pick(a): return a[0] if len(a) == 1 else f"({pick(a[:len(a) // 2])}+{pick(a[len(a) // 2:])})"     # 平衡括號，避免 ffmpeg 運算式太深
for r in csv.DictReader(open("report/aug_bg/mine_short.csv")):
    v, t = r["vid"], int(r["t"])
    if r["kind"] != "0" and r["in_hb"] == "0" and not any(abs(t - x) <= 12 for x in ex[v]) and mv(v, t) >= .03: P[v].append((t, float(r["rel"]), float(r["agree"])))
F = {os.path.basename(f)[:3] if f.split("/")[-1][0] in "ABC" else os.path.basename(f)[:-4]: f for f in glob.glob("videos/*.mp4") + glob.glob("runpod_backup/videos_extra/**/*.mp4", recursive=True)}
P = {v: a for v, a in P.items() if v in F}; Q = {}; left = N
for i, v in enumerate(sorted(P, key=lambda v: len(P[v]))):           # 少的先全拿，多的平分
    A = sorted(P[v]); B = [a for j, a in enumerate(A) if j == 0 or a[0] - A[j - 1][0] > 2 or j % 2 == 0]; k = min(len(B), CAP, int(np.ceil(left / (len(P) - i)))); Q[v] = [B[int(z)] for z in np.linspace(0, len(B) - 1, k)] if k else []; left -= k
print("合計", sum(map(len, Q.values())), {v: len(q) for v, q in Q.items()}, flush=True)
src = open("analysis/auto/build.py").read(); exec(src[src.index("def small("):src.index("def name(")]); [os.makedirs(f"{O}/{d}/train", exist_ok=True) for d in ("images", "labels")]
for v, q in Q.items():
    z = np.load(f"report/auto/trk/{v}.npz"); W, H = map(int, z["wh"]); ix = {int(a): i for i, a in enumerate(z["t"])}; q = [a for a in q if not os.path.exists(f"{O}/labels/train/m_{v}_{a[0]:06d}.txt")]
    if not q or v not in F: print(v, "略過", v in F, flush=True); continue
    need = sorted({a[0] + d for a in q for d in (-1, 0, 1)}); G = {}
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "4", "-i", F[v], "-vf", "select='" + pick([f"eq(n,{n})" for n in need]) + "'", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    for n in need:
        d = p.stdout.read(W * H * 3)
        if len(d) < W * H * 3: break
        G[n] = small(cv2.cvtColor(np.frombuffer(d, np.uint8).reshape(H, W, 3), cv2.COLOR_BGR2GRAY))
    p.stdout.close(); p.wait(); c = 0
    for t, *_ in q:
        if all(t + d in G for d in (-1, 0, 1)): cv2.imwrite(f"{O}/images/train/m_{v}_{t:06d}.jpg", cv2.merge([G[t - 1], G[t], G[t + 1]]), [1, 97, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]); open(f"{O}/labels/train/m_{v}_{t:06d}.txt", "w").write(label(z["q"][ix[t]], W, H)); c += 1
    print(v, c, flush=True)
print("SHORTDONE", flush=True)
