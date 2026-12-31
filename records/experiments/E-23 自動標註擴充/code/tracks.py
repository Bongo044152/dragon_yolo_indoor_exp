"""自動標註第 2 步：把一群老師的答案合成每幀一個標註。
  錨點  夠多老師意見一致，而且和前後幀連得起來
  靜止  兩側錨點位置幾乎相同，且這一幀沿槳身的影像和錨點幀幾乎相同 → 沿用錨點位置
  補洞  動作中很短的缺口，至少兩個老師和前後推估的位置相符 → 用那幾個老師的中位
  其餘丟掉
用法: python tracks.py 推論目錄 輸出目錄 [代號...]   輸出 <代號>.npz：t, q(端點), kind(0 丟 1 錨點 2 靜止 3 補洞), agree, hard"""
import glob, os, sys
import numpy as np, cv2

cv2.setNumThreads(1)

NEED, SPREAD = 0.5, 0.02                    # 一半以上老師落在同一群；群內中位距離 < 2% 槳長


def dist(a, b, L):                          # 兩端點取大，÷ 槳長
    return np.maximum(np.hypot(a[..., 0] - b[..., 0], a[..., 1] - b[..., 1]), np.hypot(a[..., 2] - b[..., 2], a[..., 3] - b[..., 3])) / L


def length(q): return np.maximum(np.hypot(q[..., 2] - q[..., 0], q[..., 3] - q[..., 1]), 1)


def cluster(p):                             # p: (K, 5) → 最大的一群的中位、佔全部老師的比例、群內分歧
    ok = p[:, 0] >= .25; K = len(p)
    if not ok.any(): return np.full(4, np.nan), 0., 1.
    q = p[ok, 1:]; L = np.median(length(q)); D = dist(q[:, None], q[None], L); c = (D < .04).sum(1); g = q[D[np.argmax(c)] < .04]; m = np.median(g, 0)
    return m, len(g) / K, float(np.median(dist(g, m, length(m))))


def strip(g, q, s, n=60, half=5):           # 沿槳身取一條帶狀影像（含兩側背景），做正規化
    a, b = q[:2] * s, q[2:] * s; u = (b - a) / max(np.hypot(*(b - a)), 1); v = np.array([-u[1], u[0]]); x = np.linspace(-.05, 1.05, n)[None, :, None] * (b - a) + a + np.arange(-half, half + 1)[:, None, None] * v
    z = cv2.remap(g, x[..., 0].astype(np.float32), x[..., 1].astype(np.float32), cv2.INTER_LINEAR).astype(np.float32); z -= z.mean(); return z / (np.linalg.norm(z) + 1e-6)


def track(d):
    t, p, g, (w, h) = d["t"], d["p"], d["g"], d["wh"]; T = len(t); s = g.shape[2] / w
    C = [cluster(x) for x in p]; q = np.stack([c[0] for c in C]); ag = np.array([c[1] for c in C]); sp = np.array([c[2] for c in C]); L = length(q)
    A = (ag >= NEED) & (sp < SPREAD)
    out = q.copy(); kind = np.zeros(T, int)
    for i in np.flatnonzero(A):             # 和前後錨點擬合的二次曲線比，差太多就不當錨點
        J = [j for j in range(max(0, i - 4), min(T, i + 5)) if j != i and A[j]]
        if len(J) < 5 or min(J) > i or max(J) < i: kind[i] = 1 if ag[i] >= .75 else 0; continue
        X = np.vander(np.array(J) - i, 3); e = np.linalg.lstsq(X, q[J], rcond=None)[0][2]; r = dist(e, q[i], L[i])
        if r > (.2 if ag[i] >= .75 else .05): continue      # 快速回槳時曲線本來就跟不上，多數老師同意就信老師
        kind[i] = 1; near = [j for j in range(i - 2, i + 3) if 0 <= j < T and A[j]]
        if len(near) == 5:                  # 五點二次平滑，偏離很小時才採用，避免快划被磨掉
            f = np.linalg.lstsq(np.vander(np.array(near) - i, 3), q[near], rcond=None)[0][2]
            if dist(f, q[i], L[i]) < .01: out[i] = f
    K = np.flatnonzero(kind == 1)
    if not len(K): return dict(t=t, q=out, kind=kind, agree=ag, hard=np.zeros(T, bool))
    S = {}
    def tex(i, qq, key):
        if key not in S: S[key] = strip(g[i], qq, s)
        return S[key]
    for i in np.flatnonzero(kind == 0):
        k = np.searchsorted(K, i); a, b = (K[k - 1] if k else None), (K[k] if k < len(K) else None)
        if a is not None and b is not None and dist(out[a], out[b], L[a]) < .015 and b - a <= 400: src = [a, b]
        elif (a is None or b is None) and abs((b if a is None else a) - i) <= 200: src = [b if a is None else a]
        else: src = []
        if src:
            e = np.mean([out[j] for j in src], 0) if len(src) == 1 else out[a] + (out[b] - out[a]) * (i - a) / (b - a)
            if min((strip(g[i], out[j], s) * tex(j, out[j], j)).sum() for j in src) > .93: out[i] = e; kind[i] = 2; continue
        if a is not None and b is not None and b - a <= 6:
            J = [j for j in (K[max(0, k - 3):k + 3]) if abs(j - i) <= 8]
            if len(J) < 4: continue
            e = np.linalg.lstsq(np.vander(np.array(J) - i, min(4, len(J) - 1)), out[J], rcond=None)[0][-1]; ok = p[i, :, 0] >= .1
            m = [x for x in p[i, ok, 1:] if dist(x, e, length(e)) < .05]
            if len(m) >= 2: out[i] = np.median(m, 0); kind[i] = 3
    names = list(d["names"]); P3 = [j for j, n in enumerate(names) if n[:3] in ("v12", "v15")]
    bad = (~(p[:, P3, 0] >= .25)) | ~(dist(p[:, P3, 1:], out[:, None], length(out)[:, None]) < .05)
    return dict(t=t, q=out, kind=kind, agree=ag, hard=bad.mean(1) >= .4)      # 舊模型四成以上會錯的幀 = 難題


if __name__ == "__main__":
    I, O = sys.argv[1:3]; os.makedirs(O, exist_ok=True)
    for f in sorted(glob.glob(I + "/*.npz")):
        v = os.path.basename(f)[:-4]
        if sys.argv[3:] and v not in sys.argv[3:]: continue
        o = f"{O}/{v}.npz"
        if os.path.exists(o) and os.path.getmtime(o) > max(os.path.getmtime(f), os.path.getmtime(__file__)): continue
        d = dict(np.load(f)); r = track(d); np.savez(f"{O}/{v}.npz", wh=d["wh"], **r); k = r["kind"]
        print(f"{v:16s} 幀 {len(k):5d}  錨點 {(k == 1).mean():.1%}  靜止補 {(k == 2).mean():.1%}  補洞 {(k == 3).mean():.1%}  丟 {(k == 0).mean():.1%}  難題 {(r['hard'] & (k > 0)).sum()}", flush=True)
