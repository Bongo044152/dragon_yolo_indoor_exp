"""讀標註與檢查標註。

標註檔一行一把槳，11 欄：類別、框（中心 x y、寬、高）、p1（x y 可見）、p2（x y 可見），座標是 0～1。
p1 是握把端，p2 是槳尖。每張圖應該剛好一把槳。"""
import os
from concurrent.futures import ThreadPoolExecutor

ERRORS = ("沒有標註檔", "沒有槳", "不只一把槳", "同一把槳重複標", "點數不對", "不是數字", "缺 p1", "缺 p2", "超出畫面", "p1 和 p2 重疊")
DOUBTS = ("p1 在 p2 下方", "端點在框外")


def path(image: str) -> str:
    """圖片路徑 → 標註路徑。"""
    return os.path.splitext(image.replace("\\", "/").replace("/images/", "/labels/"))[0] + ".txt"


def read(image: str) -> list[list[str]] | None:
    """每把槳一列原始欄位（字串），沒有檔案回傳 None。"""
    try:
        with open(path(image), encoding="utf-8") as fh:
            return [x.split() for x in fh if x.strip()]
    except FileNotFoundError:
        return None


def read_all(images: list[str]) -> dict[str, list[list[str]] | None]:
    """一次讀很多張。"""
    with ThreadPoolExecutor(16) as pool:
        return dict(zip(images, pool.map(read, images)))


def ends(image: str) -> tuple[float, float, float, float]:
    """第一把槳的 (p1x, p1y, p2x, p2y)，0～1。"""
    rows = read(image)
    if not rows:
        raise ValueError(f"沒有標註：{image}")
    r = [float(x) for x in rows[0]]
    return r[5], r[6], r[8], r[9]


def problems(rows: list[list[str]] | None) -> list[str]:
    """一張圖的問題，沒有就是空的。"""
    if rows is None:
        return ["沒有標註檔"]
    if not rows:
        return ["沒有槳"]
    out: list[str] = []
    if len(rows) > 1:
        out.append("同一把槳重複標" if len(set(map(tuple, rows))) < len(rows) else "不只一把槳")
    for r in rows:
        if len(r) != 11:
            out.append("點數不對")
            continue
        try:
            _, cx, cy, w, h, x1, y1, v1, x2, y2, v2 = map(float, r)
        except ValueError:
            out.append("不是數字")
            continue
        lost = [n for n, x, y, v in (("缺 p1", x1, y1, v1), ("缺 p2", x2, y2, v2)) if v == 0 or x == y == 0]
        out += lost
        if not all(0 <= v <= 1 for v in (cx, cy, w, h, x1, y1, x2, y2)):  # nan 也會落在這裡
            out.append("超出畫面")
        elif not lost:
            if max(abs(x1 - x2), abs(y1 - y2)) < .005:
                out.append("p1 和 p2 重疊")
            if y1 > y2:
                out.append("p1 在 p2 下方")
            if any(abs(x - cx) > w / 2 + .002 or abs(y - cy) > h / 2 + .002 for x, y in ((x1, y1), (x2, y2))):
                out.append("端點在框外")
    return list(dict.fromkeys(out))


def check(images: list[str]) -> dict[str, list[str]]:
    """{圖片: [問題]}，只列有問題的。同一張只看一次。"""
    rows = read_all(list(dict.fromkeys(images)))
    return {f: p for f, r in rows.items() if (p := problems(r))}


def report(bad: dict[str, list[str]], total: int) -> list[str]:
    """印出各類張數，回傳有「錯誤」的圖。可疑的不算錯，要用眼睛看。"""
    count = {k: sum(k in p for p in bad.values()) for k in ERRORS + DOUBTS}
    wrong = [f for f, p in bad.items() if any(k in ERRORS for k in p)]
    show = lambda ks: "、".join(f"{k} {count[k]}" for k in ks if count[k]) or "無"
    print(f"標註檢查 {total} 張。錯誤：{show(ERRORS)}。可疑：{show(DOUBTS)}", flush=True)
    return wrong
