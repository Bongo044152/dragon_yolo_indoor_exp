"""多場景檢查上半身骨架。用法: python scenes.py 資料夾 ID...  （需要 ID.json 骨架、ID_track.csv 槳軌跡、ID.mp4）
跳點 = 關節離前後 5 幀中位數超過 0.1 軀幹長；角度抖動 = 角度與 5 幀中位數之差的 p95。未做任何平滑。
前傾角：髖→肩對鉛直線，往膝的方向為正。
選人：從 7 個時間點對每個人各追整段，取整段手腕平均離槳最近者。輸出每支一張 8 格抽查圖 ID_check.jpg。"""
import csv, json, sys
import cv2, numpy as np
D = sys.argv[1]; J = {5: "肩", 7: "肘", 9: "腕", 11: "髖"}
iou = lambda p, q: (lambda i: i / ((p[2]-p[0])*(p[3]-p[1]) + (q[2]-q[0])*(q[3]-q[1]) - i))(max(0, min(p[2], q[2]) - max(p[0], q[0])) * max(0, min(p[3], q[3]) - max(p[1], q[1])))
def dseg(p, q): p = np.array(p[:2]); a, b = np.array(q[:2]), np.array(q[2:]); u = b - a; return np.linalg.norm(p - a - np.clip((p - a) @ u / (u @ u + 1e-9), 0, 1) * u) / np.linalg.norm(u) * 100
def med(x, w=5): h = w // 2; return np.median(np.lib.stride_tricks.sliding_window_view(np.pad(x, ((h, h),) + ((0, 0),) * (x.ndim - 1), "edge"), w, axis=0), -1)
def track(S, i0, j0):
    out = [None] * len(S)
    for rng in (range(i0, len(S)), range(i0, -1, -1)):
        box = S[i0]["box"][j0]
        for i in rng:
            b = S[i]["box"]; j = max(range(len(b)), key=lambda j: iou(box, b[j]), default=None)
            if j is not None and iou(box, b[j]) > .3: box = b[j]; out[i] = S[i]["k"][j]
    return out
def pick(S, C):
    best = None
    for i0 in np.linspace(0, len(S) - 1, 7).astype(int):
        for j0 in range(len(S[i0]["box"])):
            t = track(S, i0, j0); d = [max(dseg(k[9], c), dseg(k[10], c)) if k else 200 for k, c in zip(t, C) if c]  # 沒追到的幀以 200% 計
            m = np.mean(np.minimum(d, 200)) if d else 1e9
            if best is None or m < best[0]: best = (m, t)
    return (best[1], sum(k is None for k in best[1])) if best else ([None] * len(S), 0)
print("ID 幀 人數中位 沒人 槳漏 腕離槳中位/p95 近側 信心<.5% | 跳點% 肩 肘 腕 髖 | 前傾角 範圍 抖動 | 手肘角 範圍 抖動")
for v in sys.argv[2:]:
    S = json.load(open(f"{D}/{v}.json")); T = list(csv.DictReader(open(f"{D}/{v}_track.csv"))); n = min(len(S), len(T))
    C = [[float(t[c]) for c in ("p1x", "p1y", "p2x", "p2y")] if t["p1x"] else None for t in T[:n]]; K, lost = pick(S[:n], C)
    ok = np.array([k is not None for k in K]); A = np.array([k if k else np.full((17, 3), np.nan) for k in K], float)[ok]
    if len(A) < 50: print(v, "骨架太少", len(A)); continue
    s = 0 if A[:, [5, 7, 9, 11], 2].mean() >= A[:, [6, 8, 10, 12], 2].mean() else 1; P = A[:, :, :2]
    L = np.median(np.linalg.norm(P[:, 5 + s] - P[:, 11 + s], axis=1)); jump = {j: (np.linalg.norm(P[:, j + s] - med(P[:, j + s]), axis=1) > .1 * L).mean() * 100 for j in J}
    u = P[:, 5 + s] - P[:, 11 + s]; fw = np.sign(np.median(P[:, 13 + s, 0] - P[:, 11 + s, 0])); lean = np.degrees(np.arctan2(u[:, 0] * fw, -u[:, 1])); a, b = P[:, 5 + s] - P[:, 7 + s], P[:, 9 + s] - P[:, 7 + s]
    elb = np.degrees(np.arccos(np.clip((a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1), -1, 1))); jit = lambda x: np.percentile(np.abs(x - med(x)), 95); r = lambda x: "%d~%d" % tuple(np.percentile(x, [2, 98]))
    idx = np.flatnonzero(ok); w = [max(dseg(k[9], C[i]), dseg(k[10], C[i])) for i, k in zip(idx, A) if C[i]]
    print(v, n, int(np.median([len(x["k"]) for x in S[:n]])), lost, sum(c is None for c in C), "%.0f/%.0f" % tuple(np.percentile(w, [50, 95])), "左右"[s], "%.1f" % ((A[:, [5+s, 7+s, 9+s, 11+s], 2] < .5).any(1).mean() * 100), "|", *["%.1f" % jump[j] for j in J], "|", r(lean), "%.1f" % jit(lean), "|", r(elb), "%.1f" % jit(elb), flush=True)
    dev = np.max([np.linalg.norm(P[:, j + s] - med(P[:, j + s]), axis=1) for j in J], 0) / L; want = sorted({int(x) for x in [*idx[np.argsort(-dev)[:4]], *np.linspace(20, n - 20, 4)]}); cap = cv2.VideoCapture(f"{D}/{v}.mp4"); g = []; i = 0
    while cap.grab():
        if i in want:
            im = cap.retrieve()[1]; t = max(2, im.shape[1] // 400)
            if C[i]: cv2.line(im, *[tuple(int(z) for z in C[i][q:q+2]) for q in (0, 2)], (0, 230, 255), t)
            if K[i]:
                k = np.array(K[i]); [cv2.line(im, *[tuple(int(z) for z in k[q][:2]) for q in e], (255, 255, 0) if e[0] % 2 == (s + 1) % 2 else (150, 150, 150), t) for e in ((5, 7), (7, 9), (5, 11), (6, 8), (8, 10), (6, 12))]
            x = cv2.resize(im, (640, 360)); cv2.putText(x, f"{v} {i}", (8, 26), 0, .8, (255, 255, 255), 2); g.append(x)
        i += 1
    g += [np.zeros((360, 640, 3), np.uint8)] * (8 - len(g)); cv2.imwrite(f"{D}/{v}_check.jpg", np.vstack([np.hstack(g[q:q+2]) for q in range(0, 8, 2)]))
