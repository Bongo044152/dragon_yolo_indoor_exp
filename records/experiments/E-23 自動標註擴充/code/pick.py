"""自動標註第 3 步（本機）：決定每支影片拿哪些幀。
  難題、靜止補、補洞優先；真的靜止的幀留一份；其餘平均抽。
  ext=1：val 影片，或 val 標註幀前後 5 秒內（編號可能是原始幀號或 5 FPS 編號，兩種都算），只給「全部硬 train」的組用。
  syn=1：槳幾乎不動的清楚幀，另外做一份「三幀相同」的圖。
用法: python pick.py 標註目錄 輸出.csv"""
import collections, csv, glob, os, re, sys
import numpy as np

I, O = sys.argv[1:3]; ONLY = {"T001", "B10", "online_videos_3"}
# 名額按房間分（場景數實驗：房間數比張數重要）。房間 → (影片, 整間的名額)；沒列到的都是支架室內
ROOM = {"G": ("A01 B03 B10 B12 B15 B16 B17 C01 C02 C03", 3500), "P": ("online_videos_1 online_videos_4 online_videos_5", 4000), "Q": ("online_videos_2", 1500), "W": ("online_videos_3", 750), "K": ("online_videos_6 online_videos_7", 2400), "T": ("T001", 2500)}
CAPS = collections.defaultdict(lambda: 250, {f"L{n:03d}{k}": c for n in range(6, 56) for k, c in (("a", 320), ("b", 80), ("c", 80))} | {v: n // len(vs.split()) for vs, n in ROOM.values() for v in vs.split()})
VAL = collections.defaultdict(set)
for f in os.listdir("data/v13/dataset/images/val"):
    z = re.match(r"(online_videos_\d|[ABC]\d\d).*?_(\d{4,6})\.", f)
    if z: VAL[z[1]] |= {int(z[2]), int(z[2]) * 6}


def spaced(ix, gap, n):                     # 依序取，彼此至少隔 gap 步，太多就平均抽稀
    out = []
    for i in ix:
        if not out or i - out[-1] >= gap: out.append(i)
    return [out[j] for j in np.linspace(0, len(out) - 1, n).astype(int)] if len(out) > n else out


w = csv.writer(open(O, "w", newline="")); w.writerow("vid t grp syn ext x1 y1 x2 y2 w h".split()); tot = collections.Counter()
for f in sorted(glob.glob(I + "/*.npz")):
    d = np.load(f); v = os.path.basename(f)[:-4]; t, q, k, hard, (W, H) = d["t"], d["q"], d["kind"], d["hard"], d["wh"]
    L = np.maximum(np.hypot(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]), 1); s = np.full(len(t), np.nan)
    s[1:-1] = np.maximum(np.hypot(*(q[2:, :2] - q[:-2, :2]).T), np.hypot(*(q[2:, 2:] - q[:-2, 2:]).T)) / L[1:-1] / 4      # 每幀移動多少槳長
    near = np.full(len(t), v in ONLY)
    if v not in ONLY:
        for x in VAL[v]: near |= abs(t - x) <= 150
    ok = (k > 0) & (t > 1) & (t < t[-1] - 2) & np.isfinite(q).all(1) & (q[:, ::2] > 0).all(1) & (q[:, ::2] < W - 1).all(1) & (q[:, 1::2] > 0).all(1) & (q[:, 1::2] < H - 1).all(1) & (L > .04 * W); msg = []
    for ext, Z in ((0, ok & ~near), (1, ok & near)):
        c = CAPS[v] * Z.sum() / max(ok.sum(), 1)                                                                          # 兩部分照可用幀數分配名額
        slow = np.convolve(np.nan_to_num(s, nan=1) < .004, np.ones(9), "same") >= 7                                       # 連續靜止，不是轉向點
        F = spaced(np.flatnonzero(Z & (hard | (k > 1)) & ~slow), 1, int(c * .4))
        A = F + spaced(np.flatnonzero(Z & hard & slow), 3, int(c * .3)); used = set(A)
        B = [i for i in spaced(np.flatnonzero(Z & slow & ~hard), 4, int(c * .15)) if i not in used]; used |= set(B)
        C = spaced([i for i in np.flatnonzero(Z) if i not in used], 2, max(0, int(c) - len(used)))
        S = spaced(np.flatnonzero(Z & (k == 1) & (s < .006)), 8, int(c / 7))
        for g, ix, y in (("hard", A, 0), ("still", B, 0), ("even", C, 0), ("syn", S, 1)):
            for i in ix: w.writerow([v, t[i], g, y, ext, *q[i].round(1), W, H])
            tot[g, ext] += len(ix)
        msg.append(f"難 {len(A):3d} 靜 {len(B):3d} 平均 {len(C):3d} 合成 {len(S):3d}")
    print(f"{v:16s} 可用 {ok.sum():5d}/{len(t):5d} | {msg[0]} | 只給硬 train：{msg[1]}")
print(dict(tot))
