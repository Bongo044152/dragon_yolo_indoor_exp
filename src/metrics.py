"""考題的分組、誤差與總分。所有成績都用這一支算，不要另寫一份。

單張誤差 = 兩端點取大 ÷ 該張標註槳長（%）。漏抓 = 沒有輸出；畫錯 = 誤差 >10%；失敗 = 漏抓或畫錯。
容忍誤差 = 除以該影片全長（標註槳長 p90），扣掉標註本來就有的誤差後剩下的部分。"""
import csv
import re

import numpy as np

SIZE = np.array([1920, 1080] * 2)
GROUPS = {"T001": 149, "H01": 24, "教室": 36, "L005 回槳": 77, "L005 片頭": 19, "L051 片頭": 46, "hard": 53, "C03": 119, "B18": 20, "B10": 50, "網路影片 3": 109}
UNSEEN = ("T001", "H01", "教室")  # 沒看過的場景，不能退步
WEIGHT = {"T001": .30, "hard": .20, "C03": .125, "B18": .125, "教室": .125, "B10": .125}
TOL_IN, TOL_OUT, TOL_PERP = 4.0, 3.0, 3.0  # 沿槳往內、往外、垂直


def group(stem):
    """考題檔名 → 組別；不列入計分的回傳 None（L005 划完之後的 4 張）。"""
    name, n = stem.rsplit("_", 1)
    if name == "L005":
        return "L005 片頭" if int(n) <= 51 else "L005 回槳" if 560 <= int(n) <= 1861 else None
    if name.endswith("_hard"):
        return "hard"
    return {"L051": "L051 片頭", "online_videos_3": "網路影片 3", "B06": "教室"}.get(name, name)


def video(stem):
    return re.sub(r"(_hard)?_\d+$", "", stem)


def length(q):
    return float(np.hypot(*(q[2:] - q[:2])))


def points(row):
    return np.array([float(row[k]) for k in ("x1", "y1", "x2", "y2")]) * SIZE


def load_labels(path):
    """回傳 {(set, stem): 四個座標} 與 {影片: 參考槳長}。"""
    gt = {(r["set"], r["stem"]): points(r) for r in csv.DictReader(open(path, encoding="utf-8"))}
    by_video = {}
    for (_, stem), q in gt.items():
        by_video.setdefault(video(stem), []).append(length(q))
    return gt, {v: float(np.percentile(x, 90)) for v, x in by_video.items()}


def error(p, g):
    return 100 * max(np.hypot(*(p - g)[:2]), np.hypot(*(p - g)[2:])) / length(g)


def excess(p, g, ref):
    """超出容忍的部分（% 參考槳長），0 = 在容忍內。"""
    u = (g[:2] - g[2:]) / length(g)
    n = np.array([-u[1], u[0]])
    out = []
    for d, sign in ((p[:2] - g[:2], 1), (p[2:] - g[2:], -1)):
        along, perp = sign * (d @ u) * 100 / ref, (d @ n) * 100 / ref
        over = max(0, -along - TOL_IN) if along < 0 else max(0, along - TOL_OUT)
        out.append(np.hypot(over, max(0, abs(perp) - TOL_PERP)))
    return max(out)


def angle(p, g):
    a, b = p[2:] - p[:2], g[2:] - g[:2]
    return float(np.degrees(np.arccos(np.clip(a @ b / np.hypot(*a) / np.hypot(*b), -1, 1))))
