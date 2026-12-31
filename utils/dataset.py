"""資料集 = 一份清單：用哪些圖、各重複幾次。圖只存一份，按「圖包」分。

  records/datasets/packs/<圖包>.csv        每張圖一行標註，座標 0～1（欄位見 utils/labels.py）
  records/datasets/<DS-xx 標題>/recipe.toml   配方（人寫），寫法見 combine
  records/datasets/<DS-xx 標題>/list.csv      圖包、圖、重複。由配方產生，python tools/data.py recipe
圖包做好就不改；要加圖就做新的一包。標註以 csv 為準，YOLO 要的 txt 由 tools/data.py 產生。"""
import collections
import csv
import glob
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

BOOK = Path(__file__).resolve().parent.parent / "records/datasets"
# 圖包: (資料區裡的資料夾, 檔名)
PACKS = {
    "human": ("train/hb/images/train", "h_*.jpg"),   # 人工標註
    "auto": ("train/hb/images/train", "a_*.jpg"),    # 自動標註
    "still": ("train/hb/images/train", "s_*.jpg"),   # 合成靜止
    "short": ("train/hb/images/new", "*.jpg"),       # 短槳：m 在動、s 靜止、r 人工在動、k 人工靜止
    "exam": ("exam/images", "*.webp"),               # 考題
}

FILE = re.compile(r"[a-z]\d?_(.+?)_(\d+)(?:_\d)?\.jpg$")
Rows = dict[tuple[str, str], int]  # {(圖包, 圖): 重複次數}


def kind(f: str) -> str:
    """圖的種類，就是檔名第一個字。"""
    return os.path.basename(f)[0]


def video(f: str) -> str:
    """圖檔名 → 影片代號。檔名是「種類_影片_幀號」，後面可能再加 _0。"""
    return FILE.match(os.path.basename(f))[1]


def table(path: str | Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def scenes() -> dict[str, str]:
    """{影片: 場地}"""
    return {r["影片"]: r["場地"] for r in table(BOOK / "videos.csv")}


def rows(name: str) -> Rows:
    """資料集 name（例如 DS-hb）的 list.csv。"""
    found = list(BOOK.glob(f"{name} */list.csv"))
    if len(found) != 1:
        raise SystemExit(f"{name} 沒有 list.csv")
    return {(r["圖包"], r["圖"]): int(r["重複"]) for r in table(found[0])}


def thin(keys: list[tuple[str, str]], cap: int) -> list[tuple[str, str]]:
    """每支影片最多留 cap 張，照影格順序平均抽，頭尾都留。"""
    groups = collections.defaultdict(list)
    for k in sorted(keys, key=lambda k: (video(k[1]), int(FILE.match(k[1])[2]), k)):
        groups[video(k[1])].append(k)
    return [v[i] for v in groups.values() for i in (range(len(v)) if len(v) <= cap else np.linspace(0, len(v) - 1, cap).round().astype(int))]


def combine(parts: list[dict[str, Any]]) -> Rows:
    """照配方挑圖，依圖包、圖名排序。配方是一串來源，每個來源：
      from = "DS-v13" 或 pack = "auto"    從某個資料集，或某個圖包
      repeat = 3                          重複次數，會乘上來源原本的
      kinds = "ms"                        只要這些種類（檔名第一個字）
      scenes、skip_scenes = ["窗草地"]     只要、不要哪些場地（records/datasets/videos.csv）
      videos、skip_videos = ["A01"]        只要、不要哪些影片
      last_frame = 282                    只要到第幾幀
      per_video = 100                     每支影片最多幾張，照影格順序平均抽"""
    place = scenes()
    out: Rows = {}
    for part in parts:
        p = dict(part)
        name, pack, repeat = p.pop("from", None), p.pop("pack", None), p.pop("repeat", 1)
        if (name is None) == (pack is None) or (pack and pack not in PACKS):
            raise SystemExit(f"來源要剛好寫 from 或 pack 其中一個，圖包有 {'、'.join(PACKS)}：{part}")
        if odd := set(p) - {"kinds", "scenes", "skip_scenes", "videos", "skip_videos", "last_frame", "per_video"}:
            raise SystemExit(f"不認得 {odd}：{part}")
        if lost := {*p.get("scenes", ()), *p.get("skip_scenes", ())} - set(place.values()) | {*p.get("videos", ()), *p.get("skip_videos", ())} - set(place):
            raise SystemExit(f"videos.csv 沒有 {lost}")
        got = rows(name) if name else {(pack, r["圖"]): 1 for r in table(BOOK / f"packs/{pack}.csv")}
        new = {}
        for (k, f), n in got.items():
            v = video(f)
            if (kind(f) in p.get("kinds", kind(f)) and place[v] in p.get("scenes", (place[v],)) and place[v] not in p.get("skip_scenes", ())
                    and v in p.get("videos", (v,)) and v not in p.get("skip_videos", ()) and int(FILE.match(f)[2]) <= p.get("last_frame", 10 ** 9)):
                new[k, f] = n * repeat
        if cap := p.get("per_video"):
            new = {x: new[x] for x in thin(list(new), cap)}
        if not new:
            raise SystemExit(f"這個來源一張圖都沒挑到：{part}")
        if both := out.keys() & new.keys():
            raise SystemExit(f"有 {len(both)} 張圖出現在兩個來源，例如 {sorted(both)[0][1]}：{part}")
        out |= new
    return dict(sorted(out.items()))


def files(data: str, got: Rows) -> list[str]:
    """訓練清單：圖檔路徑，重複的圖連續出現。"""
    return [f"{data}/{PACKS[p][0]}/{f}" for (p, f), n in got.items() for _ in range(n)]


def listing(data: str, name: str, parts: dict[str, list[dict[str, Any]]] | None = None) -> list[str]:
    """資料集的訓練清單。name 是資料集編號，或實驗自己的組合 parts（experiment.toml 的 [datasets]）裡的名稱。"""
    return files(data, combine(parts[name]) if name in (parts or {}) else rows(name))


def images(data: str, pack: str) -> list[str]:
    """資料區裡屬於這個圖包的圖。"""
    folder, pattern = PACKS[pack]
    return [f.replace("\\", "/") for f in sorted(glob.glob(f"{data}/{folder}/{pattern}"))]


def count(files: list[str]) -> dict[str, int]:
    return dict(collections.Counter(map(kind, files)))


def write(folder: str, root: str, files: list[str]) -> str:
    """寫出 list.txt 與 data.yaml，回傳 yaml 路徑。"""
    with open(f"{folder}/list.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(files) + "\n")
    with open(f"{folder}/data.yaml", "w", encoding="utf-8") as fh:
        fh.write(f"path: {root}\ntrain: {folder}/list.txt\nval: {folder}/list.txt\nkpt_shape: [2, 3]\nflip_idx: [0, 1]\nkpt_oks_sigmas: [0.05, 0.05]\nnames:\n  0: paddle\n")
    return f"{folder}/data.yaml"
