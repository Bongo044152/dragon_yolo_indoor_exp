"""推論後處理：撿回低信心 → 補短缺口 → 靜止長缺口搬位置 → 依速度平滑。不需要重練模型。
補缺口可改用三次曲線（curve），平滑可改成固定 11 幀（sg11），見 E-30、E-32。

軌跡 q 是 N x 5：信心, p1x, p1y, p2x, p2y。來源代號：0 模型、1 撿回、2 補線、3 搬位置、-1 沒有。"""
import cv2
import numpy as np

CONF, LOW = .25, .01          # 正式門檻、撿回的最低信心
GATE, GAP, WIN, K = .15, 3, 6, 3  # 撿回的距離上限（槳長）、補線最長幀數、擬合視窗、每側取幾幀
REACH, MOVE, AGREE, KEEP = 15, .25, .1, .6  # 搬位置：參考幀範圍、最大位移、兩端一致、特徵點保留率
CURVE = 8  # 曲線最長補幾幀，只在 1～8 幀測過
SLOW, FAST = 3.0, 8.0         # 槳尖每幀移動（% 槳長）：以下用 11 幀窗、以上不平滑、中間 7 幀


def gaps(ok: np.ndarray) -> list[np.ndarray]:
    """連續缺口，每段是幀號陣列。"""
    m = np.flatnonzero(~ok)
    return np.split(m, np.flatnonzero(np.diff(m) > 1) + 1) if len(m) else []


def track(q: np.ndarray, ok: np.ndarray, t: int) -> np.ndarray | None:
    """用 t 前後可信的幀擬合 t 的位置；只有一側有就回傳 None。"""
    a = [i for i in range(t - 1, max(-1, t - WIN - 1), -1) if ok[i]][:K]
    b = [i for i in range(t + 1, min(len(q), t + WIN + 1)) if ok[i]][:K]
    if not a or not b:
        return None
    i = np.array(a + b)
    deg = 3 if len(a) >= 2 and len(b) >= 2 else 1
    return np.linalg.lstsq(np.vander(i - t, deg + 1), q[i, 1:], rcond=None)[0][-1]


def slope(P: np.ndarray, ok: np.ndarray, i: int, side: int) -> np.ndarray | None:
    """缺口邊 i 往外（side -1 左、+1 右）每幀移動多少：看 WIN 幀內第 2 近的可信幀。"""
    c = [j for j in range(i + side, i + side * (WIN + 1), side) if 0 <= j < len(P) and ok[j]][:2]
    return (P[c[-1]] - P[i]) / (c[-1] - i) if c else None


def curve(q: np.ndarray, ok: np.ndarray, g: np.ndarray) -> np.ndarray:
    """三次 Hermite 曲線接起缺口 g 的兩端；算不出斜率就用直線。"""
    P, a, b = q[:, 1:], g[0] - 1, g[-1] + 1
    t = b - a
    u = (np.arange(1, t) / t)[:, None]
    va, vb = slope(P, ok, a, -1), slope(P, ok, b, 1)
    if va is None or vb is None:
        return (1 - u) * P[a] + u * P[b]
    return (2 * u**3 - 3 * u**2 + 1) * P[a] + (u**3 - 2 * u**2 + u) * va * t + (3 * u**2 - 2 * u**3) * P[b] + (u**3 - u**2) * vb * t


def fill(q: np.ndarray, curved: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """撿回低信心、補短缺口（預設 GAP 幀以內；curved 用曲線，CURVE 幀以內）。回傳新軌跡與來源。"""
    q = q.copy()
    ok = q[:, 0] >= CONF
    src = np.where(ok, 0, -1)
    base = ok.copy()
    for t in np.flatnonzero(~ok).tolist():
        if not q[t, 0] >= LOW:
            continue
        p = track(q, base, t)
        if p is not None and max(np.hypot(*(p - q[t, 1:])[:2]), np.hypot(*(p - q[t, 1:])[2:])) < GATE * np.hypot(*(p[2:] - p[:2])):
            ok[t], src[t] = True, 1
    base = ok.copy()
    for g in gaps(base):
        if len(g) > (CURVE if curved else GAP) or g[0] == 0 or g[-1] == len(q) - 1:
            continue
        if curved:
            q[g, 1:], ok[g], src[g] = curve(q, base, g), True, 2
            continue
        for t in g.tolist():
            p = track(q, base, t)
            if p is not None:
                q[t, 1:], ok[t], src[t] = p, True, 2
    q[:, 0] = np.where(ok, np.maximum(np.nan_to_num(q[:, 0]), CONF), 0)
    return q, src


def carry(A: np.ndarray, B: np.ndarray, q: np.ndarray) -> np.ndarray | None:
    """用槳身周圍的特徵點把 A 幀的槳搬到 B 幀；不可靠就回傳 None。"""
    p = q.reshape(2, 2)
    L = np.hypot(*(p[1] - p[0]))
    m = np.zeros(A.shape, np.uint8)
    cv2.line(m, *[tuple(int(v) for v in x) for x in p], 255, max(int(.12 * L), 9))
    k = cv2.goodFeaturesToTrack(A, 80, .005, 4, mask=m)
    if k is None or len(k) < 10:
        return None
    lk = dict(winSize=(15, 15), maxLevel=3)
    r, s, _ = cv2.calcOpticalFlowPyrLK(A, B, k, None, **lk)
    z, _, _ = cv2.calcOpticalFlowPyrLK(B, A, r, None, **lk)
    good = (s.ravel() > 0) & (np.abs(z - k).reshape(-1, 2).max(1) < 1)
    if good.sum() < max(10, KEEP * len(k)):
        return None
    T, inl = cv2.estimateAffinePartial2D(k[good], r[good], ransacReprojThreshold=1.5)
    if T is None or inl.mean() < KEEP or abs(np.hypot(T[0, 0], T[1, 0]) - 1) > .05:
        return None
    n = p @ T[:, :2].T + T[:, 2]
    return n.ravel() if np.hypot(*(n - p).T).max() < MOVE * L else None


def chain(G: list[np.ndarray], r: int, p: np.ndarray, ts: list[int]) -> dict[int, np.ndarray]:
    """從參考幀 r 往 ts 一路搬；搬不動就改用最後搬到的那幀，再不行就停。"""
    out: dict[int, np.ndarray] = {}
    key, kp, last, lp, d = r, p, r, p, 1 if ts[-1] > r else -1
    for t in range(r + d, ts[-1] + d, d):
        n = carry(G[key], G[t], kp)
        if n is None and last != key:
            key, kp = last, lp
            n = carry(G[key], G[t], kp)
        if n is None:
            break
        last, lp, out[t] = t, n, n
    return out


def hold(q: np.ndarray, G: list[np.ndarray], s: float) -> tuple[np.ndarray, np.ndarray]:
    """補靜止長缺口。G[t] 是灰階畫面，s 是座標縮放。兩端不一致時信參考幀信心高的那端。"""
    q = q.copy()
    src = np.zeros(len(q), int)
    ok = q[:, 0] >= CONF
    for g in gaps(ok):
        sides = []
        before = [i for i in range(max(0, g[0] - REACH), g[0]) if ok[i]]
        after = [i for i in range(g[-1] + 1, min(len(q), g[-1] + 1 + REACH)) if ok[i]]
        for x, ts in ((before, g.tolist()), (after, g[::-1].tolist())):
            if x:
                r = max(x, key=lambda i: q[i, 0])
                sides.append((q[r, 0], chain(G, r, q[r, 1:] * s, ts)))
        for t in g.tolist():
            c = [(w, d[t]) for w, d in sides if t in d]
            if not c:
                continue
            if len(c) == 2:
                a, b = c[0][1], c[1][1]
                if max(np.hypot(*(a - b)[:2]), np.hypot(*(a - b)[2:])) > AGREE * np.hypot(*(a[2:] - a[:2])):
                    c = [max(c, key=lambda z: z[0])]
            q[t] = [CONF, *(np.mean([z for _, z in c], 0) / s)]
            src[t] = 3
    return q, src


def speed(P: np.ndarray, i: int) -> float:
    """第 i 幀附近槳尖每幀移動多少（% 槳長），算不出來是 nan。"""
    L = np.nanmedian([np.hypot(*(p[2:] - p[:2])) for p in P[max(0, i - 2):i + 3]])
    d = [np.hypot(*(P[j + 1, 2:] - P[j, 2:])) for j in range(max(0, i - 2), min(len(P) - 1, i + 2))]
    d = [x for x in d if not np.isnan(x)]
    return 100 * np.median(d) / L if d else np.nan


def smooth(P: np.ndarray, fixed: bool = False) -> np.ndarray:
    """二次多項式平滑，窗長看速度（fixed 一律 11 幀），遇到缺口就切段。P 是 N x 4，沒有位置填 nan。"""
    out = P.copy()
    for i in np.flatnonzero(~np.isnan(P[:, 0])).tolist():
        v = 0 if fixed else speed(P, i)
        if v > FAST:
            continue
        h = (7 if v > SLOW else 11) // 2
        a = b = i
        while a > max(0, i - h) and not np.isnan(P[a - 1, 0]):
            a -= 1
        while b < min(len(P) - 1, i + h) and not np.isnan(P[b + 1, 0]):
            b += 1
        x = np.arange(a, b + 1) - i
        out[i] = [np.polyval(np.polyfit(x, P[a:b + 1, c], min(2, b - a)), 0) for c in range(4)]
    return out
