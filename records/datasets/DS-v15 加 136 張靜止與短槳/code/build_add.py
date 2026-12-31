"""組出要加進 v13 train 的 136 張：候選留用 76 + 重標 45 + 片尾留用 15。三幀灰階 [t-1,t,t+1]、原解析度、無損 webp；框 = 端點外接框四邊加 15% 槳長（同 v13）。輸出 data/add136/{images,labels}/train"""
import glob, json, os, shutil, subprocess
import cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
O = "data/add136"; Z = np.array([1920, 1080, 1920, 1080.]); cv2.setNumThreads(1)
for d in ("images", "labels"): os.makedirs(f"{O}/{d}/train", exist_ok=True)
def line(q):  # q：正規化端點；以 16:9 像素座標算外擴
    a = np.array(q) * Z; m = .15 * np.hypot(a[0] - a[2], a[1] - a[3]); l, r = min(a[0], a[2]) - m, max(a[0], a[2]) + m; t, b = min(a[1], a[3]) - m, max(a[1], a[3]) + m
    l, t, r, b = max(l, 0), max(t, 0), min(r, 1920), min(b, 1080)
    return "0 %.6f %.6f %.6f %.6f %.6f %.6f 2 %.6f %.6f 2\n" % ((l + r) / 3840, (t + b) / 2160, (r - l) / 1920, (b - t) / 1080, *q)
def pts(p): d = {int(l.split()[0]): l.split()[1:3] for l in open(p) if l.strip()}; return [float(x) for x in (*d[0], *d[1])]
e = [0]
for p in glob.glob("data/v13_pack/ds/labels/train/*.txt"):
    v = [float(x) for x in open(p).read().split()]; w = [float(x) for x in line([v[i] for i in (5, 6, 8, 9)]).split()]; e.append(max(abs(a - b) for a, b in zip(v, w)))
print("框公式與 v13 最大差", max(e), "超過 1e-4 的張數", sum(x > 1e-4 for x in e))
R = json.load(open("data/cloud_new/result_121.json")); C = json.load(open("data/cloud_new/cand.json")); J = {}
for o in C: J[o["id"]] = (o["g"], o["f"], pts(f"data/cloud_new/relabel_lbl/{o['id']}.pts.txt") if R[o["id"]]["choice"] == "redo" else [float(x) for x in np.array(o["q"]) / Z])
def cut(g):
    P = {f: s for s, (h, f, _) in J.items() if h == g}; v = glob.glob(f"videos/{g}*.mp4")[0]
    w, h = map(int, subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", v], capture_output=True, text=True).stdout.strip().split(",")[:2])
    p = subprocess.Popen(["ffmpeg", "-v", "quiet", "-threads", "2", "-i", v, "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE); i, G, r = 0, {}, []
    while i <= max(P) + 1 and len(d := p.stdout.read(w * h * 3)) == w * h * 3:
        if {i - 1, i, i + 1} & P.keys(): G[i] = cv2.cvtColor(np.frombuffer(d, np.uint8).reshape(h, w, 3), cv2.COLOR_BGR2GRAY)
        if i - 1 in P:
            s = P[i - 1]; im = cv2.merge([G[i - 2], G[i - 1], G[i]]); cv2.imwrite(f"{O}/images/train/{s}.webp", im, [cv2.IMWRITE_WEBP_QUALITY, 101]); open(f"{O}/labels/train/{s}.txt", "w").write(line(J[s][2]))
            f = lambda x: cv2.resize(x, (640, 360), interpolation=cv2.INTER_AREA).astype(float); K = [cv2.cvtColor(cv2.imread(f"data/cloud_new/frames/{s}/{k}.jpg"), cv2.COLOR_BGR2GRAY) for k in range(11)]
            r.append((s, [int(np.argmin([abs(f(im[:, :, c]) - f(k)).mean() for k in K])) for c in range(3)]))
        G.pop(i - 3, None); i += 1
    p.kill(); return r
with ThreadPoolExecutor(3) as X: A = sum(X.map(cut, sorted({v[0] for v in J.values()})), [])
print("三通道應為 [4,5,6]，不符：", [a for a in A if a[1] != [4, 5, 6]])
for s, v in json.load(open("runpod_backup/pts_v9/new61_pick_20261222.json")).items():
    if v["choice"] == "keep": shutil.copyfile(f"data/extra_tail61/images/val/{s}.webp", f"{O}/images/train/{s}.webp"); open(f"{O}/labels/train/{s}.txt", "w").write(line(pts(f"runpod_backup/pts_v9/new61_e3/{s}.pts.txt")))
st = lambda d: {os.path.splitext(f)[0] for f in os.listdir(d)}
a, b = st(f"{O}/images/train"), st(f"{O}/labels/train"); print("圖", len(a), "標註", len(b), "一致", a == b, "與 v13 train 重複", len(a & st("data/v13_pack/ds/labels/train")), "val 重複", len(a & st("data/v13_pack/ds/labels/val")))
V = {s.split("_")[0] for s in st("data/v13_pack/ds/labels/val")}; print("和 val 同影片:", sorted({s[:3] for s in a} & V)); print({g: sum(s.startswith(g) for s in a) for g in sorted({s[:3] for s in a})})
