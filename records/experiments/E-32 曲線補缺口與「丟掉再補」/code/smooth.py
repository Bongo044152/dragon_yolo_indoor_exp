"""依動作速度選平滑窗：慢 = SG11、中 = SG7、快 = 不平滑（2 次多項式，漏抓處切段）。
P 是 (幀數, 4) 的 p1x,p1y,p2x,p2y，漏抓填 nan。門檻與比較見 study.py。
用法: python smooth.py 軌跡.csv 輸出.csv   （改寫 p1x_sg..p2y_sg，多一欄 sg_win）"""
import csv
import sys

import numpy as np

SLOW, FAST = 3.0, 8.0  # 槳尖每幀移動占槳長 %


def speed(P, i):
    L = np.nanmedian([np.hypot(*(p[2:] - p[:2])) for p in P[max(0, i - 2):i + 3]])
    d = [np.hypot(*(P[j + 1, 2:] - P[j, 2:])) for j in range(max(0, i - 2), min(len(P) - 1, i + 2))]
    d = [x for x in d if not np.isnan(x)]
    return 100 * np.median(d) / L if d else np.nan


def sg(P, i, win):
    h = win // 2
    a = b = i
    while a > max(0, i - h) and not np.isnan(P[a - 1, 0]):
        a -= 1
    while b < min(len(P) - 1, i + h) and not np.isnan(P[b + 1, 0]):
        b += 1
    x = np.arange(a, b + 1) - i
    return np.array([np.polyval(np.polyfit(x, P[a:b + 1, c], min(2, b - a)), 0) for c in range(4)])


def window(P, i):
    s = speed(P, i)
    return 1 if s > FAST else 7 if s > SLOW else 11


def smooth(P):
    out, win = P.copy(), np.zeros(len(P), int)
    for i in np.flatnonzero(~np.isnan(P[:, 0])):
        win[i] = window(P, i)
        if win[i] > 1:
            out[i] = sg(P, i, win[i])
    return out, win


if __name__ == "__main__":
    rows = list(csv.DictReader(open(sys.argv[1])))
    keys = ("p1x", "p1y", "p2x", "p2y")
    P = np.array([[float(r[k]) if r[k] else np.nan for k in keys] for r in rows])
    Q, win = smooth(P)
    w = csv.DictWriter(open(sys.argv[2], "w", newline=""), [k for k in rows[0] if k != "sg_win"] + ["sg_win"] + [k + "_sg" for k in keys if k + "_sg" not in rows[0]])
    w.writeheader()
    for r, q, n in zip(rows, Q, win):
        r.update({k + "_sg": "" if np.isnan(v) else round(float(v), 1) for k, v in zip(keys, q)}, sg_win=int(n) or "")
        w.writerow(r)
    print(len(rows), "幀；窗長分布", {int(k): int((win == k).sum()) for k in (11, 7, 1)})
