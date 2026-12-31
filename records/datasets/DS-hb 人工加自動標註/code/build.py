"""自動標註第 4 步（租用機）：抽三幀灰階圖、寫標籤，組成各組的訓練集（檔案用硬連結，不重複佔空間）。
圖先縮到長邊 960（和訓練時載入的縮法相同），存 JPEG 97、不降色度取樣。框 = 兩端點外接框，四邊各放寬 15% 槳長。
檔名開頭：h 人工 train、v 人工 val、a 自動、s 合成靜止、x／y 同 a／s 但來自 val 影片。
組別：c 只有人工 train；b 人工 train＋自動；f 全部硬 train（再加 val 與 val 影片）；g = f 再加 L 系列 14 支。人工標註放 3 份。
已存在的圖不重寫（訓練中的組用硬連結指著同一個檔）。組別不含 f 時略過 val 與 val 影片。
用法: python build.py pick.csv 影片目錄 人工資料集 輸出目錄 [組別，預設 cbf]"""
import collections, csv, glob, json, os, subprocess, sys
from multiprocessing import Pool
import cv2, numpy as np

PICK, VD, HU, OUT = sys.argv[1:5]; GR = (sys.argv[5:] or ["cbf"])[0]; done = lambda k: os.path.exists(f"{OUT}/pool/{k}.txt"); J = [cv2.IMWRITE_JPEG_QUALITY, 97, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
ROOM_EXAM = {"B02", "B04", "B05", "B06", "B07", "B08", "B09"}      # 教室只當考題，val 裡的也不能進訓練
YAML = "kpt_shape: [2, 3]\nflip_idx: [0, 1]\nnames:\n  0: paddle\ntrain: images/train\nval: images/train\nkpt_oks_sigmas: [0.05, 0.05]\n"


def small(x):
    h, w = x.shape[:2]; r = 960 / max(h, w); return cv2.resize(x, (round(w * r), round(h * r)), interpolation=cv2.INTER_LINEAR)


def label(q, W, H):
    m = .15 * np.hypot(q[2] - q[0], q[3] - q[1]); x0, x1 = max(0, min(q[0], q[2]) - m), min(W, max(q[0], q[2]) + m); y0, y1 = max(0, min(q[1], q[3]) - m), min(H, max(q[1], q[3]) + m)
    n = [(x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H]
    return "0 " + " ".join(f"{z:.6f}" for z in n) + f" {q[0] / W:.6f} {q[1] / H:.6f} 2 {q[2] / W:.6f} {q[3] / H:.6f} 2\n"


def name(r): return f"{'asxy'[(r['syn'] == '1') + 2 * (r['ext'] == '1')]}_{r['vid']}_{int(r['t']):06d}"


def one(job):
    v, R = job; R = [r for r in R if not done(name(r))]
    if not R: return v, 0, 0
    cv2.setNumThreads(1); W, H = int(R[0]["w"]), int(R[0]["h"]); rng = np.random.default_rng(sum(map(ord, v)))
    need = {int(r["t"]) + k for r in R for k in (-1, 0, 1)}; by = collections.defaultdict(list); [by[int(r["t"]) + 1].append(r) for r in R]; G = {}
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "2", "-i", f"{VD}/{v}.mp4", "-vsync", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE); n = 0
    for i in range(max(need) + 1):
        d = p.stdout.read(W * H * 3)
        if len(d) < W * H * 3: break
        if i in need: G[i] = small(cv2.cvtColor(np.frombuffer(d, np.uint8).reshape(H, W, 3), cv2.COLOR_BGR2GRAY))
        for r in by.get(i, ()):
            t = int(r["t"]); s = r["syn"] == "1"; k = name(r)
            im = cv2.merge([np.clip(G[t] + rng.normal(0, 1.2, G[t].shape), 0, 255).round().astype(np.uint8) for _ in range(3)]) if s else cv2.merge([G[t - 1], G[t], G[t + 1]])
            cv2.imwrite(f"{OUT}/pool/{k}.jpg", im, J); open(f"{OUT}/pool/{k}.txt", "w").write(label([float(r[c]) for c in ("x1", "y1", "x2", "y2")], W, H)); n += 1
        G.pop(i - 3, None)
    p.kill(); return v, n, len(R)


def human(f):
    cv2.setNumThreads(1); k = ("v_" if "/val/" in f else "h_") + os.path.basename(f).rsplit(".", 1)[0]
    if done(k): return
    cv2.imwrite(f"{OUT}/pool/{k}.jpg", small(cv2.imread(f)), J)
    open(f"{OUT}/pool/{k}.txt", "w").write(open(f.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt").read())


if __name__ == "__main__":
    os.makedirs(OUT + "/pool", exist_ok=True); V = collections.defaultdict(list); [V[r["vid"]].append(r) for r in csv.DictReader(open(PICK)) if "f" in GR or r["ext"] == "0"]
    with Pool(5) as p:
        for z in p.imap_unordered(one, sorted(V.items(), key=lambda z: -len(z[1]))): print(*z, flush=True)
    with Pool(10) as p: p.map(human, [f for f in sorted(glob.glob(HU + "/images/*/*.webp")) if os.path.basename(f)[:3] not in ROOM_EXAM and ("f" in GR or "/val/" not in f)], chunksize=8)
    K = [os.path.basename(f)[:-4] for f in sorted(glob.glob(OUT + "/pool/*.jpg"))]; out = {}
    for g, use in (("c", "h"), ("b", "has"), ("f", "hvasxy"), ("g", "hvasxy")):
        if g not in GR: continue
        for d in ("images/train", "labels/train"): os.makedirs(f"{OUT}/{g}/{d}", exist_ok=True)
        open(f"{OUT}/{g}/data_sigma.yaml", "w").write(YAML); n = 0
        for k in K:
            if k[0] not in use or (k[2] == "L" and g != "g"): continue
            for c in range(3 if k[0] in "hv" else 1):
                for e, d in (("jpg", "images"), ("txt", "labels")):
                    o = f"{OUT}/{g}/{d}/train/{k}_{c}.{e}"
                    if not os.path.exists(o): os.link(f"{OUT}/pool/{k}.{e}", o)
                n += 1
        out[g] = n
    json.dump(out, open(f"{OUT}/size_{GR}.json", "w")); print("BUILDDONE", out, flush=True)
