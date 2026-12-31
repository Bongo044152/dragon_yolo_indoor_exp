"""逐幀端點座標的整片後處理。所有影片同一組參數。

用法: postproc.py 推論.csv 輸出.csv --width 影片寬度
輸入欄位 frame,time_s,detected,conf,p1x,p1y,p2x,p2y；frame 不連續處視為不同片段。
輸出在原欄位後加 p1x_pp..p2y_pp 與標記欄，另寫 <輸出>_events.csv（異常時間表）。
--width 只用來把 SG7 的位移上限「2 px（960 寬預覽尺度）」換算成原片像素。
"""
import argparse

import numpy as np
import pandas as pd

# 組員描述沒寫的門檻，全是本實作的假設。L = 附近的槳長中位數。
SPIKE_T = 0.10        # 突跳：進、出、偏離前後內插都超過 SPIKE_T * L
SPIKE_RUN = 3         # 突跳最多連續幾幀
GAP_MAX = 5           # 最多補幾幀缺點
GAP_CONF = 0.5        # 缺口兩端的最低信心
GAP_STEP = 0.25       # 缺口兩端平均每幀位移上限（* L）
LEN_HALF = 7          # 槳長參考值：前後 7 幀中位數
LEN_T = 0.12          # 與參考值相差超過 12% 視為異常
H_MED_HALF = 8        # Hermite 偵測：速度參考的半窗
H_STALL = 0.35        # 卡住：速度 < 0.35 倍參考值
H_CATCH = 1.8         # 追上：速度 > 1.8 倍參考值
H_CATCH_ABS = 0.03    # 追上的最小位移（* L）
H_BACK_ABS = 0.02     # 反向跳的最小位移（* L）
H_JUMP_ABS = 0.08     # 單次急跳：|d(P2-P1)| > 0.08 L
H_JUMP_REL = 3.0      # 且 > 3 倍參考值
H_MAX_LEN = 8         # 合併後超過 8 幀不重建
H_ACCEPT = 0.6        # 重建後最大二階差分需降到原本的 0.6 倍以下
LOW_CONF = 0.5
SG_MAIN, SG_A, SG_B = 11, 5, 7
SG_B_GAIN, SG_B_CAP960 = 0.85, 2.0

ALL_STEPS = ("spike", "fill", "spike2", "length", "hermite", "sg11", "sg5", "sg7")


def runs(mask):
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    cut = np.flatnonzero(np.diff(idx) > 1) + 1
    return [(g[0], g[-1] + 1) for g in np.split(idx, cut)]


def norm(v):
    return np.linalg.norm(v, axis=-1)


def local_len(p1, p2, t, half=15):
    s = slice(max(0, t - half), t + half + 1)
    return np.nanmedian(norm(p2[s] - p1[s]))


def savgol(y, win):
    """二次 SG；片段兩端用不對稱的可用幀擬合。y: (n,) 或 (n, k)。"""
    n, half = len(y), win // 2
    if n < 4:
        return y.copy()
    out = y.copy()
    for t in range(n):
        a, b = max(0, t - half), min(n, t + half + 1)
        x = np.arange(a, b) - t
        out[t] = np.polyfit(x, y[a:b], 2)[-1]
    return out


def spike(p1, p2, flag):
    for k in range(1, SPIKE_RUN + 1):
        a = 1
        while a + k < len(p2):
            seg = p2[a - 1:a + k + 1]
            if not np.isnan(seg).any():
                thr = SPIKE_T * local_len(p1, p2, a)
                w = (np.arange(1, k + 1) / (k + 1))[:, None]
                interp = seg[0] + w * (seg[-1] - seg[0])
                enter, leave = norm(seg[1] - seg[0]), norm(seg[-1] - seg[-2])
                if (min(enter, leave) > thr and norm(seg[1:-1] - interp).min() > thr
                        and norm(seg[-1] - seg[0]) / (k + 1) < 0.5 * min(enter, leave)):
                    p2[a:a + k] = interp
                    flag[a:a + k] = True
                    a += k
            a += 1


def fill(p1, p2, conf, flag):
    valid = ~np.isnan(p2[:, 0])
    for a, b in runs(~valid):
        n = b - a
        if n > GAP_MAX or a == 0 or b == len(p2):
            continue
        if not (conf[a - 1] >= GAP_CONF and conf[b] >= GAP_CONF):
            continue
        L = (norm(p2[a - 1] - p1[a - 1]) + norm(p2[b] - p1[b])) / 2
        if max(norm(p1[b] - p1[a - 1]), norm(p2[b] - p2[a - 1])) / (n + 1) > GAP_STEP * L:
            continue
        w = (np.arange(1, n + 1) / (n + 1))[:, None]
        for p in (p1, p2):
            p[a:b] = p[a - 1] + w * (p[b] - p[a - 1])
        flag[a:b] = True


def length_repair(p1, p2, flag):
    for a, b in runs(~np.isnan(p2[:, 0])):
        q1, q2 = p1[a:b].copy(), p2[a:b].copy()
        L = norm(q2 - q1)
        n = b - a
        ref = np.array([np.median(np.delete(L[max(0, t - LEN_HALF):t + LEN_HALF + 1], min(t, LEN_HALF)))
                        if n > 3 else L[t] for t in range(n)])
        bad = np.abs(L / ref - 1) > LEN_T
        if bad.all() or not bad.any():
            continue
        x = np.arange(n)
        target = np.interp(x, x[~bad], L[~bad])
        for t in np.flatnonzero(bad):
            lo, hi = max(0, t - 2), min(n - 1, t + 2)
            dev = [norm(q[t] - (q[lo] + (q[hi] - q[lo]) * ((t - lo) / (hi - lo)))) for q in (q1, q2)]
            u = (q2[t] - q1[t]) / L[t]
            if dev[0] > dev[1]:
                p1[a + t] = q2[t] - u * target[t]
            else:
                p2[a + t] = q1[t] + u * target[t]
            flag[a + t] = True


def hermite_detect(v, p1, p2):
    """回傳 [(起, 迄, 類型)]，為片段內的異常幀（含迄）。"""
    d = np.diff(v, axis=0, prepend=v[:1])  # d[t] = v[t] - v[t-1]
    s = norm(d)
    out = []
    for t in range(2, len(v) - 2):
        near = np.r_[s[max(1, t - H_MED_HALF):t], s[t + 2:t + H_MED_HALF + 1]]
        if len(near) < 4:
            continue
        med = np.median(near)
        L = local_len(p1, p2, t)
        if s[t] > H_JUMP_ABS * L and s[t] > H_JUMP_REL * med:
            out.append((t - 1, t, "jump"))
        if s[t] < H_STALL * med and s[t + 1] > H_CATCH * med and s[t + 1] > H_CATCH_ABS * L:
            out.append((t, t, "stall"))
        if (s[t] > H_BACK_ABS * L and d[t] @ d[t - 1] < 0 and d[t] @ d[t + 1] < 0
                and d[t - 1] @ d[t + 1] > 0):
            out.append((t - 1, t, "back"))
    return out


def hermite(p1, p2, flag, events, frames):
    for a, b in runs(~np.isnan(p2[:, 0])):
        q1, q2 = p1[a:b], p2[a:b]
        n = b - a
        merged = []
        for i0, i1, kind in sorted(hermite_detect(q2 - q1, q1, q2)):
            if merged and i0 <= merged[-1][1] + 1:
                merged[-1][1] = max(merged[-1][1], i1)
                merged[-1][2].add(kind)
            else:
                merged.append([i0, i1, {kind}])
        for i0, i1, kinds in merged:
            s, e = i0 - 2, i1 + 2  # 錨點；重建 s+1..e-1
            status = "rebuilt"
            if i1 - i0 + 3 > H_MAX_LEN:
                status = "skip_long"
            elif s < 2 or e > n - 3:
                status = "skip_edge"
            else:
                m0 = (q2[s] - q2[s - 2]) / 2
                m1 = (q2[e + 2] - q2[e]) / 2
                v = q2 - q1
                if ((v[s] - v[s - 2]) @ (v[e + 2] - v[e])) < 0:
                    status = "skip_reversal"
                else:
                    h = e - s
                    u = (np.arange(1, h) / h)[:, None]
                    new = ((2 * u**3 - 3 * u**2 + 1) * q2[s] + (u**3 - 2 * u**2 + u) * h * m0
                           + (-2 * u**3 + 3 * u**2) * q2[e] + (u**3 - u**2) * h * m1)
                    trial = q2.copy()
                    trial[s + 1:e] = new
                    rough = lambda z: norm(np.diff(z[s - 1:e + 2], 2, axis=0)).max()
                    if rough(trial - q1) < H_ACCEPT * rough(v):
                        q2[s + 1:e] = new
                        flag[a + s + 1:a + e] = True
                    else:
                        status = "skip_no_gain"
            events.append((int(frames[a + i0]), int(frames[a + i1]), "+".join(sorted(kinds)), status))


def sg_geom(p1, p2, win=SG_MAIN):
    for a, b in runs(~np.isnan(p2[:, 0])):
        c = (p1[a:b] + p2[a:b]) / 2
        v = p2[a:b] - p1[a:b]
        th = np.unwrap(np.arctan2(v[:, 1], v[:, 0]))
        c, th, L = savgol(c, win), savgol(th, win), savgol(norm(v), win)
        half = np.c_[np.cos(th), np.sin(th)] * (L / 2)[:, None]
        p1[a:b], p2[a:b] = c - half, c + half


def sg_xy(p1, p2, win=SG_MAIN):
    for a, b in runs(~np.isnan(p2[:, 0])):
        p1[a:b], p2[a:b] = savgol(p1[a:b], win), savgol(p2[a:b], win)


def sg_p2(p2, win, gain=1.0, cap=None):
    for a, b in runs(~np.isnan(p2[:, 0])):
        d = gain * (savgol(p2[a:b], win) - p2[a:b])
        if cap is not None:
            d *= np.minimum(1, cap / np.maximum(norm(d), 1e-9))[:, None]
        p2[a:b] += d


def process(df, width, steps=ALL_STEPS, main="geom"):
    """df 依 frame 排序。回傳 (p1, p2, flags, events)。"""
    df = df.sort_values("frame").reset_index(drop=True)
    frames = df.frame.to_numpy()
    n = len(df)
    p1 = df[["p1x", "p1y"]].to_numpy(float).copy()
    p2 = df[["p2x", "p2y"]].to_numpy(float).copy()
    conf = df.conf.to_numpy(float)
    flags = {k: np.zeros(n, bool) for k in ("spike", "filled", "length", "hermite")}
    events = []
    cut = np.flatnonzero(np.diff(frames) != 1) + 1
    for a, b in zip(np.r_[0, cut], np.r_[cut, n]):
        q1, q2, c, fr = p1[a:b], p2[a:b], conf[a:b], frames[a:b]
        f = {k: v[a:b] for k, v in flags.items()}
        if "spike" in steps:
            spike(q1, q2, f["spike"])
        if "fill" in steps:
            fill(q1, q2, c, f["filled"])
        if "spike2" in steps:
            spike(q1, q2, f["spike"])
        if "length" in steps:
            length_repair(q1, q2, f["length"])
        if "hermite" in steps:
            hermite(q1, q2, f["hermite"], events, fr)
        if "sg11" in steps:
            (sg_geom if main == "geom" else sg_xy)(q1, q2)
        if "sg5" in steps:
            sg_p2(q2, SG_A)
        if "sg7" in steps:
            sg_p2(q2, SG_B, SG_B_GAIN, SG_B_CAP960 * width / 960)
    return p1, p2, flags, events


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--width", type=int, required=True)
    a = ap.parse_args()
    df = pd.read_csv(a.src).sort_values("frame").reset_index(drop=True)
    p1, p2, flags, events = process(df, a.width)
    for name, col in zip(("p1x_pp", "p1y_pp", "p2x_pp", "p2y_pp"), (*p1.T, *p2.T)):
        df[name] = np.round(col, 2)
    for k, v in flags.items():
        df[f"fix_{k}"] = v.astype(int)
    df["low_conf"] = (~(df.conf >= LOW_CONF)).astype(int)
    df.to_csv(a.dst, index=False)
    fps_t = dict(zip(df.frame, df.time_s))
    ev = [(s, e, fps_t[s], fps_t[e], k, st) for s, e, k, st in events]
    for flag, name in ((flags["spike"], "spike"), (flags["filled"], "filled"), (flags["length"], "length"),
                       (np.isnan(p2[:, 0]), "missing"), (df.low_conf.to_numpy(bool), "low_conf")):
        for s, e in runs(flag):
            ev.append((df.frame[s], df.frame[e - 1], df.time_s[s], df.time_s[e - 1], name, ""))
    pd.DataFrame(sorted(ev), columns=["frame_start", "frame_end", "t_start", "t_end", "type", "status"]).to_csv(
        a.dst.rsplit(".", 1)[0] + "_events.csv", index=False)


if __name__ == "__main__":
    main()
