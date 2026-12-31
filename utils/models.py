"""模型名稱。一個模型只有一種叫法：實驗編號_組名_s<seed>，例如 E-20_finetune_bw_s2；中途的某一輪再加 e9。
正式採用的才有版本號，例如 v1.5。新舊名稱對照在 records/models/names.csv。"""
import csv
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BOOK = ROOT / "records/models/names.csv"
VAL = ROOT / "records/val"


def table() -> dict[str, dict[str, str]]:
    """{名稱: 對照表的一列}"""
    with open(BOOK, encoding="utf-8", newline="") as fh:
        return {r["名稱"]: r for r in csv.DictReader(fh)}


def seed(name: str) -> str | None:
    m = re.search(r"_s(\d+)(e\d+)?$", name)
    return m[1] if m else None


def halfway(name: str) -> bool:
    """中途某一輪的權重，例如 ..._s2e3。"""
    return bool(re.search(r"_s\d+e\d+$", name))


def weights(data: str, name: str) -> str:
    """名稱或 .pt 路徑 → 權重檔路徑。"""
    if name.endswith(".pt"):
        return name
    rows = table()
    if kind := rows.get(name, {}).get("輸入"):  # 對照表的「輸入」空白就是三幀灰階 960
        raise SystemExit(f"{name} 的輸入是{kind}，現在的程式只餵三幀灰階 960，跑出來的結果不能用")
    new = f"{data}/weights/{name}.pt"
    if name not in rows and (hit := [n for n, r in rows.items() if r["舊名"] == name]):
        raise SystemExit(f"{name} 現在叫 {hit[0]}")
    if os.path.exists(new):
        return new
    old = rows.get(name, {}).get("權重")  # 檔案還沒改名時，用對照表記的檔名
    if old and os.path.exists(f"{data}/weights/{old}"):
        return f"{data}/weights/{old}"
    raise SystemExit(f"沒有 {name} 的權重" + (f"，先跑 python tools/weights.py pull {name}" if rows.get(name, {}).get("SHA256") else ""))


def has_weights(data: str, name: str) -> bool:
    try:
        return bool(weights(data, name))
    except SystemExit:
        return False


def known(data: str) -> list[str]:
    """所有模型，照對照表的順序；新練好還沒登記的排在後面。"""
    more = [p.stem for p in (VAL / "predictions").glob("*.csv")] + [p.stem for p in Path(data, "weights").glob("*.pt")]
    rows = table()
    old = {r["舊名"] for r in rows.values()}
    return list(rows) + sorted({n for n in more if n not in rows and n not in old})


def expand(data: str, name: str) -> list[str]:
    """模型名稱 → 自己；組名（不帶 seed）→ 這組每個 seed。"""
    names = known(data)
    if name in names:
        return [name]
    hit = [n for n in names if re.fullmatch(re.escape(name) + r"_s\d+", n)]
    if not hit:
        weights(data, name)  # 舊名或打錯，會說明原因
    return hit
