"""C03 驗證。r2PRc（支架＋網路 600 張，換進 60 張 C03：訓練的 16 張＋val 的 44 張，其中 30 張短槳）；另外兩組把訓練集裡 16 張 C03（全是槳很短的畫面）換成同樣張數的別的窗草地圖，其他不變。先重現原本的名單再換。
用法: python make_noc03.py ds13 v16清單.csv 輸出目錄   → 輸出 cap100x（v16 的底）、r2GRx（窗草地＋支架 600 張）與名單"""
import collections, csv, os, random, re, shutil, sys
import numpy as np
src, man, out = sys.argv[1:4]; vid = lambda f: re.sub(r"_\d+\.\w+$", "", f); F = sorted(os.listdir(f"{src}/images/train")); V = collections.defaultdict(list)
for f in F: V[vid(f)].append(f)
assert len(F) == 1994
cap = [f for v in sorted(V) for f in (V[v] if len(V[v]) <= 100 else [V[v][i] for i in np.linspace(0, len(V[v]) - 1, 100).round().astype(int)])]
want = {r["stem"] for r in csv.DictReader(open(man)) if r["split"] == "train" and r["source"] == "v13"}; assert {f[:-5] for f in cap} == want, "cap100 名單重現不了"
G, R = "A01 B03 C01 C03".split(), "A02 A04 A05 A06 B18".split(); rnd = random.Random(2)   # 以下照 make_rooms.py，房間 GR、抽樣種子 2
def fair(c, n):
    q = dict.fromkeys(c, 0)
    while n and (o := [k for k in c if q[k] < c[k]]):
        for k in sorted(o, key=lambda k: q[k])[:n]: q[k] += 1; n -= 1
    return q
gr = []
for vs in (G, R):
    for v, m in fair({v: len(V[v]) for v in sorted(vs)}, 300).items(): L = V[v]; o = rnd.random(); gr += [L[int((i + o) * len(L) / m) % len(L)] for i in range(m)]
w = csv.writer(open(f"{out}/swap.csv", "w", newline="")); w.writerow(["set", "out", "in"])
for name, S in (("cap100x", cap), ("r2GRx", gr)):
    bad = sorted(f for f in S if vid(f) == "C03"); assert len(set(S)) == len(S) and len(bad) == 16, len(bad)
    pool = [f for v in ("A01", "C01", "B03") for f in V[v] if f not in S]; more = [f for v in R for f in V[v] if f not in S]
    new = [pool[i] for i in np.linspace(0, len(pool) - 1, 16).round().astype(int)] if len(pool) >= 16 else pool + [more[i] for i in np.linspace(0, len(more) - 1, 16 - len(pool)).round().astype(int)]
    T = [f for f in S if f not in bad] + new; assert len(set(T)) == len(S); w.writerows([name, a[:-5], b[:-5]] for a, b in zip(bad, new)); d = f"{out}/{name}"; shutil.rmtree(d, ignore_errors=True)
    for x in ("images", "labels"): os.makedirs(f"{d}/{x}/train")
    for f in T: os.link(f"{src}/images/train/{f}", f"{d}/images/train/{f}"); shutil.copy(f"{src}/labels/train/{f[:-5]}.txt", f"{d}/labels/train/")
    print(name, len(S), "→", len(T), "換進來", dict(collections.Counter(map(vid, new))), "現在各影片", dict(collections.Counter(map(vid, T))))
P = ["online_videos_1", "online_videos_4", "online_videos_5"]; rnd = random.Random(4); pr = []   # r2PR_s4 的 600 張，照 make_rooms.py
for vs in (P, R):
    for v, m in fair({v: len(V[v]) for v in sorted(vs)}, 300).items(): L = V[v]; o = rnd.random(); pr += [L[int((i + o) * len(L) / m) % len(L)] for i in range(m)]
assert len(set(pr)) == 600; val = sorted(f for f in os.listdir(f"{src}/images/val") if vid(f) == "C03"); ln = lambda f: (lambda q: np.hypot((q[8] - q[5]) * 16, (q[9] - q[6]) * 9) / 4.5)([float(c) for c in open(f"{src}/labels/val/{f[:-5]}.txt").read().split()])
sh = [f for f in val if ln(f) < .7]; ot = [f for f in val if f not in sh]; add = [("train", f) for f in V["C03"]] + [("val", f) for f in sh + [ot[i] for i in np.linspace(0, len(ot) - 1, 44 - len(sh)).round().astype(int)]]; assert len(add) == 60
bad = [q[i] for q in ([f for f in pr if vid(f) in P], [f for f in pr if vid(f) in R]) for i in np.linspace(0, 299, 30).round().astype(int)]; d = f"{out}/r2PRc"; shutil.rmtree(d, ignore_errors=True)
for x in ("images", "labels"): os.makedirs(f"{d}/{x}/train")
for q, f in [("train", f) for f in pr if f not in bad] + add: os.link(f"{src}/images/{q}/{f}", f"{d}/images/train/{f}"); shutil.copy(f"{src}/labels/{q}/{f[:-5]}.txt", f"{d}/labels/train/")
w.writerows(["r2PRc", a[:-5], b[:-5]] for a, (_, b) in zip(bad, add)); print("r2PRc", len(os.listdir(f"{d}/images/train")), "短槳", len(sh), dict(collections.Counter(vid(f) for f in os.listdir(f"{d}/images/train"))))
