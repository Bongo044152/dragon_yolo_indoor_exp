"""場景數實驗：總張數固定 600，只變場景（房間）數。從 ds13（v1.2 的 1,994 張）抽。用法: python make_rooms.py ds13 輸出名 房間代號 抽樣seed
房間：G 窗草地、R 支架室內、P 網路 1/4/5（同一間）、Q 網路 2、W 網路 3、K 網路 6/7（同一間）。每間張數盡量相等，間內各影片輪流、依時間均勻取。"""
import collections, os, random, re, sys
ROOM = {**dict.fromkeys("A01 B03 C01 C03".split(), "G"), **dict.fromkeys("A02 A04 A05 A06 B18".split(), "R"), "online_videos_1": "P", "online_videos_4": "P", "online_videos_5": "P", "online_videos_2": "Q", "online_videos_3": "W", "online_videos_6": "K", "online_videos_7": "K"}
src, out, rooms, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); N, rnd = 600, random.Random(seed)
F = sorted(os.listdir(f"{src}/images/train")); V = collections.defaultdict(list)
for f in F: V[re.sub(r"_\d+\.\w+$", "", f)].append(f)
assert set(V) == set(ROOM), set(V) ^ set(ROOM); size = {r: sum(len(V[v]) for v in V if ROOM[v] == r) for r in rooms}
def fair(cap, n):   # 平均分，不夠的全給，剩下的再平分
    q = dict.fromkeys(cap, 0)
    while n and (o := [k for k in cap if q[k] < cap[k]]):
        for k in sorted(o, key=lambda k: q[k])[:n]: q[k] += 1; n -= 1
    return q
pick = []
for r, n in fair(size, N).items():
    for v, m in fair({v: len(V[v]) for v in sorted(V) if ROOM[v] == r}, n).items():
        L = V[v]; o = rnd.random(); pick += [L[int((i + o) * len(L) / m) % len(L)] for i in range(m)]
assert len(set(pick)) == N, len(set(pick))
for d in ("images/train", "labels/train"): os.makedirs(f"{out}/{d}")
for f in pick: os.link(f"{src}/images/train/{f}", f"{out}/images/train/{f}"); t = os.path.splitext(f)[0] + ".txt"; os.link(f"{src}/labels/train/{t}", f"{out}/labels/train/{t}")
for d in ("images", "labels"): os.symlink(os.path.abspath(f"{src}/{d}/val"), f"{out}/{d}/val")
open(f"{out}/data_sigma.yaml", "w").write(open(f"{src}/data_sigma.yaml").read())
c = collections.Counter(re.sub(r"_\d+\.\w+$", "", f) for f in pick); print(out, rooms, dict(collections.Counter(ROOM[re.sub(r"_\d+\.\w+$", "", f)] for f in pick)), "影片數", len(c))
