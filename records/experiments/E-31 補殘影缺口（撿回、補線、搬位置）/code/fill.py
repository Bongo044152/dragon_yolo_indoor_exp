"""補殘影缺口（推論後處理，不用重練）。輸入 N x 5（信心, p1x, p1y, p2x, p2y），信心 <0.25 視為漏抓。
1. 撿回：低信心（>=0.01）的偵測，離前後軌跡 GATE 以內就收。 2. 補線：剩下 <=GAP 幀、前後都有的缺口，用前後軌跡內插。
軌跡 = 前後各取最近 K 幀（WIN 幀內）對時間擬合：兩邊都有 >=2 點用三次，否則用一次。長缺口（完全靜止、沒有槳）不碰。"""
import numpy as np
CONF, LOW, GATE, GAP, WIN, K = .25, .01, .15, 3, 6, 3


def track(q, ok, t):
    """用 t 前後可信的幀估 t 的位置；只有一邊有就回傳 None。"""
    a = [i for i in range(t - 1, max(-1, t - WIN - 1), -1) if ok[i]][:K]; b = [i for i in range(t + 1, min(len(q), t + WIN + 1)) if ok[i]][:K]
    if not a or not b: return None
    i = np.array(a + b); d = 3 if len(a) >= 2 and len(b) >= 2 else 1
    return np.linalg.lstsq(np.vander(i - t, d + 1), q[i, 1:], rcond=None)[0][-1]


def fill(q, step=2):
    """回傳 (新的 N x 5, 來源 0 原本 1 撿回 2 補線 -1 仍漏)。step=1 只撿回。"""
    q = q.copy(); ok = q[:, 0] >= CONF; src = np.where(ok, 0, -1); o0 = ok.copy()
    for t in np.flatnonzero(~ok):
        if not q[t, 0] >= LOW: continue
        p = track(q, o0, t)
        if p is not None and max(np.hypot(*(p - q[t, 1:])[:2]), np.hypot(*(p - q[t, 1:])[2:])) < GATE * np.hypot(*(p[2:] - p[:2])): ok[t] = True; src[t] = 1
    if step > 1:
        o1 = ok.copy(); m = np.flatnonzero(~o1)
        for g in np.split(m, np.flatnonzero(np.diff(m) > 1) + 1) if len(m) else []:
            if len(g) > GAP or g[0] == 0 or g[-1] == len(q) - 1: continue
            for t in g:
                p = track(q, o1, t)
                if p is not None: q[t, 1:] = p; ok[t] = True; src[t] = 2
    q[:, 0] = np.where(ok, np.maximum(np.nan_to_num(q[:, 0]), CONF), 0); return q, src
