"""一張圖的誤差怎麼算。所有成績都用這一支，不要另寫一份；分組與統計在 src/val.py。

單張誤差 = 兩端點取大 ÷ 該張標註槳長（%）。漏抓 = 沒有輸出。
失敗 = 漏抓、誤差 >10%、超出容忍、角度 >3°，中一項就算。嚴重 = 連續 5 幀裡有 3 張以上失敗。大錯 = 只看漏抓與誤差 >10%。
容忍誤差 = 除以該影片全長（標註槳長 p90），扣掉標註本來就有的誤差後剩下的部分。"""
import re

import numpy as np

SIZE = np.array([1920, 1080] * 2)
BAD = 10  # 誤差上限，% 槳長
TILT = 3  # 角度上限，度
SPAN, ROW = 5, 3  # 連續 SPAN 幀裡失敗 ROW 張以上算嚴重
TOL_IN, TOL_OUT, TOL_PERP = 4.0, 3.0, 3.0  # 沿槳往內、往外、垂直


def video(stem: str) -> str:
    return re.sub(r"(_hard)?_\d+$", "", stem)


def length(q: np.ndarray) -> float:
    return float(np.hypot(*(q[2:] - q[:2])))


def points(row: dict[str, str]) -> np.ndarray:
    return np.array([float(row[k]) for k in ("x1", "y1", "x2", "y2")]) * SIZE


def lengths(labels: dict[tuple[str, str], np.ndarray]) -> dict[str, float]:
    """{影片: 參考槳長}"""
    by_video: dict[str, list[float]] = {}
    for (_, stem), q in labels.items():
        by_video.setdefault(video(stem), []).append(length(q))
    return {v: float(np.percentile(x, 90)) for v, x in by_video.items()}


def error(p: np.ndarray, g: np.ndarray) -> float:
    return 100 * max(np.hypot(*(p - g)[:2]), np.hypot(*(p - g)[2:])) / length(g)


def excess(p: np.ndarray, g: np.ndarray, ref: float) -> float:
    """超出容忍的部分（% 參考槳長），0 = 在容忍內。"""
    u = (g[:2] - g[2:]) / length(g)
    n = np.array([-u[1], u[0]])
    out = []
    for d, sign in ((p[:2] - g[:2], 1), (p[2:] - g[2:], -1)):
        along, perp = sign * (d @ u) * 100 / ref, (d @ n) * 100 / ref
        over = max(0, -along - TOL_IN) if along < 0 else max(0, along - TOL_OUT)
        out.append(np.hypot(over, max(0, abs(perp) - TOL_PERP)))
    return max(out)


def angle(p: np.ndarray, g: np.ndarray) -> float:
    a, b = p[2:] - p[:2], g[2:] - g[:2]
    return float(np.degrees(np.arccos(np.clip(a @ b / np.hypot(*a) / np.hypot(*b), -1, 1))))
