"""由 recipe.toml 產生 list.csv 與 recipe.md。用法: python tools/data.py recipe [DS-xx ...]"""
import csv
import io
import sys
from collections import Counter, defaultdict

from project import ROOT, tomllib
from record import Record

sys.path.insert(0, str(ROOT))
from utils import dataset  # noqa: E402

COLUMN = {"h": "人工", "r": "人工", "a": "自動", "m": "自動", "s": "靜止", "k": "靜止"}  # 種類 → 大表的欄
KINDS = ("人工", "自動", "靜止")
SHORT, ASPECT = .3, 16 / 9  # 短槳：槳長不到畫面高的 30%；訓練圖都是 16:9


def short_paddles() -> set[tuple[str, str]]:
    out = set()
    for pack in dataset.PACKS:
        if pack == "exam":
            continue
        for r in dataset.table(dataset.BOOK / f"packs/{pack}.csv"):
            x1, y1, x2, y2 = (float(r[k]) for k in ("p1x", "p1y", "p2x", "p2y"))
            if (((x1 - x2) * ASPECT) ** 2 + (y1 - y2) ** 2) ** .5 < SHORT:
                out.add((pack, r["圖"]))
    return out


def grid(head: list[str], rows: list[list[str]]) -> str:
    line = lambda x: "| " + " | ".join(x) + " |"
    return "\n".join([line(head), line(["---"] * len(head)), *map(line, rows)]) + "\n"


def cells(rows: dataset.Rows, total: int, short: set) -> list[str]:
    """人工、自動、靜止、不重複、每輪張數、佔比、短槳"""
    n = Counter(COLUMN[dataset.kind(f)] for _, f in rows)
    each = sum(rows.values())
    return [*(f"{n[k]:,}" for k in KINDS), f"{len(rows):,}", f"{each:,}", f"{100 * each / total:.1f}%", f"{len(rows.keys() & short):,}"]


def changes(new: dataset.Rows, old: dataset.Rows) -> list[str]:
    """和前一版的差別，一項一行。"""
    out = []
    for word, xs in (("多了", new.keys() - old.keys()), ("少了", old.keys() - new.keys())):
        if xs:
            kinds = Counter(COLUMN[dataset.kind(f)] for _, f in xs)
            videos = Counter(dataset.video(f) for _, f in xs)
            who = "、".join(f"{v} {n}" for v, n in sorted(videos.items())) if len(videos) <= 8 else f"{len(videos)} 支影片"
            out.append(f"- {word} {len(xs):,} 張（{'、'.join(f'{k} {kinds[k]:,}' for k in KINDS if kinds[k])}）：{who}")
    again = Counter((COLUMN[dataset.kind(k[1])], old[k], new[k]) for k in new.keys() & old.keys() if new[k] != old[k])
    out += [f"- {k}標註每張重複 {a} → {b} 次（{n:,} 張）" for (k, a, b), n in sorted(again.items())]
    return out or ["- 內容相同"]


def describe(part: dict) -> str:
    rest = [f"{k} = {v}" for k, v in part.items() if k not in ("from", "pack", "repeat")]
    return part.get("from", f"圖包 {part.get('pack')}") + (f"（{'；'.join(rest)}）" if rest else "")


def page(r: Record, parts: list[dict], rows: dataset.Rows, short: set) -> str:
    total, place = sum(rows.values()), dataset.scenes()
    by_video: dict[str, dataset.Rows] = defaultdict(dict)
    by_scene: dict[str, dataset.Rows] = defaultdict(dict)
    for (p, f), n in rows.items():
        by_video[dataset.video(f)][p, f] = n
        by_scene[place[dataset.video(f)]][p, f] = n
    each = lambda x: -sum(x.values())
    order = sorted(by_scene, key=lambda s: each(by_scene[s]))
    many = {k: {n for (_, f), n in rows.items() if COLUMN[dataset.kind(f)] == k} for k in KINDS}
    head = [k + (f" ×{max(many[k])}" if len(many[k]) == 1 and max(many[k]) > 1 else "") for k in KINDS] + ["不重複", "每輪張數", "佔比", "短槳"]
    source = []
    for p in parts:
        got = dataset.combine([p])
        source.append([describe(p), f"{len(got):,}", f"×{p.get('repeat', 1)}", f"{sum(got.values()):,}", f"{100 * sum(got.values()) / total:.1f}%"])
    out = [f"<!-- 由 python tools/data.py recipe 產生，不要手改；要改就改 recipe.toml -->\n# {r.id} {r.title}",
           f"不重複 {len(rows):,} 張，每輪訓練 {total:,} 張，{len(by_video)} 支影片，短槳 {len(rows.keys() & short):,} 張。\n",
           "## 由什麼組成", grid(["來源", "不重複", "重複", "每輪張數", "佔比"], source)]
    if r.parent:
        old = list(dataset.BOOK.glob(f"{r.parent} */list.csv"))
        out += [f"## 和前一版 {r.parent} 的差別", *(changes(rows, dataset.rows(r.parent)) if old else ["前一版沒有清單，無法比較"]), ""]
    out += ["## 場地小計", grid(["場地", "影片", *head], [[s, str(len({dataset.video(f) for _, f in by_scene[s]})), *cells(by_scene[s], total, short)] for s in order]),
            "## 每支影片", grid(["場地", "影片", *head], [[s, v, *cells(x, total, short)] for s in order for v, x in sorted(by_video.items(), key=lambda t: (each(t[1]), t[0])) if place[v] == s]),
            "人工、自動、靜止、短槳都是不重複的張數；每輪張數才算進重複。短槳＝槳長不到畫面高的 30%。"]
    return "\n".join(out) + "\n"


def build(r: Record, short: set) -> dict[str, str]:
    """{檔名: 內容}"""
    parts = tomllib.loads((r.folder / "recipe.toml").read_text(encoding="utf-8"))["parts"]
    rows = dataset.combine(parts)
    fh = io.StringIO()
    w = csv.writer(fh, lineterminator="\n")
    w.writerows([("圖包", "圖", "重複"), *((p, f, n) for (p, f), n in rows.items())])
    return {"list.csv": fh.getvalue(), "recipe.md": page(r, parts, rows, short)}


def recipes(recs: dict[str, Record]) -> list[Record]:
    """有配方的資料集，前一版排前面（後面的可能從它挑圖）。"""
    have = [r for r in recs.values() if r.kind == "DS" and r.folder and (r.folder / "recipe.toml").exists()]
    depth = lambda r: 1 + depth(recs[r.parent]) if r.parent in recs else 0
    return sorted(have, key=depth)
