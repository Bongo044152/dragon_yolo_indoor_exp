"""val 成績。所有模型的預測都在 records/val/，這裡只負責算和過濾；沒跑過的模型會先跑。

  python tools/run.py val                               完整大表：所有模型 × 所有組 × 所有指標
  python tools/run.py val E-20 [--baseline 模型]         只看 experiment.toml 的 [views]
  python tools/run.py val 模型 模型 --baseline 模型      跨實驗比較，模型可來自任何實驗
模型可以寫組名（不帶 _s2），代表每個 seed。--version 1 用舊版的 val。結果存到 tmp/val/。

  images.csv        每張圖：從哪一版加入、圖包、組（空白 = 不計分）。要多觀察一種情況就加圖，不改舊的
  groups.csv        組的順序與說明
  predictions/      每個模型一個檔，每張圖的預測座標"""
import argparse
import csv
import os
import re
import subprocess
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from experiment import load_experiment
from utils import dataset, metrics as M, models

DATA = os.environ["DB_DATA"]
Key = tuple[str, str]  # (set, stem)，一張圖
ALL = "全部"


@dataclass(frozen=True)
class Val:
    version: int
    labels: dict[Key, np.ndarray]  # 標註的四個座標
    group: dict[Key, str]          # 計分的圖屬於哪一組
    image: dict[Key, str]          # 圖檔路徑
    length: dict[str, float]       # 影片 → 參考槳長
    weight: dict[str, float]       # 組 → 總分權重；順序就是顯示順序

    def size(self, g: str) -> int:
        return len(self.group) if g == ALL else sum(x == g for x in self.group.values())


@dataclass(frozen=True)
class Shot:
    """一張圖的成績；漏抓的 error 是 inf。"""
    error: float
    excess: float = 0
    angle: float = 0
    severe: bool = False  # 附近連續 M.SPAN 幀裡失敗 M.ROW 張以上

    @property
    def miss(self) -> bool:
        return bool(np.isinf(self.error))

    @property
    def big(self) -> bool:
        """大錯：漏抓或誤差超過 10%。2026-12-31 以前的「失敗」就是這個。"""
        return self.error > M.BAD

    @property
    def fail(self) -> bool:
        """失敗：漏抓、誤差、容忍、角度，中一項就算。"""
        return self.big or self.excess > 0 or self.angle > M.TILT


def table(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def load(version: int | None = None) -> Val:
    rows = table(models.VAL / "images.csv")
    top = max(int(r["版本"]) for r in rows)
    version = version or top
    if not 1 <= version <= top:
        raise SystemExit(f"val 只有 1～{top} 版")
    packs = {p: {(r["set"], r["stem"]): M.points(r) for r in table(dataset.BOOK / f"packs/{p}.csv")} for p in {r["圖包"] for r in rows}}
    labels, group, image = {}, {}, {}
    for r in sorted(rows, key=lambda r: int(r["版本"])):
        if int(r["版本"]) > version:
            break
        k = r["set"], r["stem"]  # 同一張圖後來修正過標註，新的蓋掉舊的
        labels[k] = packs[r["圖包"]][k]
        image[k] = f"{DATA}/{dataset.PACKS[r['圖包']][0]}/{k[0]}__{k[1]}.webp"
        group.pop(k, None)
        if r["組"]:
            group[k] = r["組"]
    weight = {r["組"]: float(r["總分權重"] or 0) for r in table(models.VAL / "groups.csv")}
    if lost := set(group.values()) - set(weight):
        raise SystemExit(f"groups.csv 沒有 {lost}")
    used = set(group.values())
    return Val(version, labels, group, image, M.lengths(labels), {g: w for g, w in weight.items() if g in used})


def predictions(name: str) -> dict[Key, np.ndarray | None]:
    """{圖: 四個座標}，漏抓是 None；沒跑過的模型是空的。"""
    f = models.VAL / f"predictions/{name}.csv"
    return {(r["set"], r["stem"]): M.points(r) if r["x1"] else None for r in table(f)} if f.exists() else {}


def ensure(val: Val, names: list[str]) -> None:
    """還沒跑過的圖先跑完（用 GPU，登記成一個任務）。權重已經不在的模型就只用現有的預測。"""
    todo = [n for n in names if not val.labels.keys() <= (done := predictions(n)).keys() and (not done or models.has_weights(DATA, n))]
    if todo:
        print(f"還沒跑過，先跑：{'、'.join(todo)}", flush=True)
        if subprocess.run([sys.executable, str(models.ROOT / "tools/run.py"), "predict", *todo]).returncode:
            raise SystemExit("沒有跑完，看上面的訊息")


def clusters(keys: Iterable[Key]) -> set[Key]:
    """擠在一起的圖：影格號連續 M.SPAN 幀的範圍裡，keys 占了 M.ROW 幀以上。"""
    clips: dict[str, dict[int, list[Key]]] = {}
    for k in keys:
        clips.setdefault(M.video(k[1]), {}).setdefault(int(k[1].rsplit("_", 1)[1]), []).append(k)
    out: set[Key] = set()
    for clip in clips.values():
        for start in clip:  # 從每一幀往後看一個範圍
            near = [i for i in range(start, start + M.SPAN) if i in clip]
            if len(near) >= M.ROW:
                out |= {k for i in near for k in clip[i]}
    return out


def shots(val: Val, name: str) -> dict[Key, Shot]:
    out = {}
    for k, p in predictions(name).items():
        if k in val.group:
            q = val.labels[k]
            out[k] = Shot(np.inf) if p is None else Shot(M.error(p, q), M.excess(p, q, val.length[M.video(k[1])]), M.angle(p, q))
    for k in clusters(k for k, s in out.items() if s.fail):
        out[k] = replace(out[k], severe=True)
    return out


SEVERE = "嚴重"
# 指標: (怎麼算, 小數位)。都是越低越好
METRICS: dict[str, tuple[Callable[[list[Shot]], float], int]] = {
    "失敗": (lambda x: sum(s.fail for s in x), 0),
    SEVERE: (lambda x: sum(s.severe for s in x), 0),
    "漏抓": (lambda x: sum(s.miss for s in x), 0),
    "誤差>10%": (lambda x: sum(s.big and not s.miss for s in x), 0),
    "超出容忍": (lambda x: sum(s.excess > 0 for s in x), 0),
    "角度>3°": (lambda x: sum(s.angle > M.TILT for s in x), 0),
    "大錯": (lambda x: sum(s.big for s in x), 0),
    "中位誤差%": (lambda x: np.median([s.error for s in x]), 2),
    "p95 誤差%": (lambda x: np.percentile([s.error for s in x], 95, method="lower"), 1),
}
TOTAL = "總分"  # 各組平均誤差加權，只有「全部」有
Scores = dict[tuple[str, str], float]  # {(指標, 組): 數值}，沒跑齊的組不在裡面


def score(val: Val, name: str) -> Scores:
    """一個模型的完整成績，已四捨五入，之後的差值用看得到的數字相減。"""
    got = shots(val, name)
    linked = {val.group[k] for k in clusters(val.group)}  # 圖夠密的組，其他組量不到嚴重
    out: Scores = {}
    for g in (ALL, *val.weight):
        x = [s for k, s in got.items() if g in (ALL, val.group[k])]
        if len(x) != val.size(g):
            continue
        out |= {(m, g): round(float(f(x)), n) for m, (f, n) in METRICS.items() if m != SEVERE or g == ALL or g in linked}
    if ("失敗", ALL) in out:
        mean = lambda g: np.mean([min(s.error, 100) for k, s in got.items() if val.group[k] == g])
        out[TOTAL, ALL] = round(float(sum(w * mean(g) for g, w in val.weight.items() if w)), 2)
    return out


def number(m: str, v: float | None) -> str:
    return "—" if v is None else "漏抓" if np.isinf(v) else f"{v:.{2 if m == TOTAL else METRICS[m][1]}f}"


def against(m: str, v: float | None, base: float | None) -> str:
    """數值加上和 baseline 的差，變好用粗體。"""
    if v is None or base is None or np.isinf(v) or np.isinf(base):
        return number(m, v)
    d = round(v - base, 2)
    s = f"{number(m, v)} ({f'{d:+.{METRICS[m][1]}f}' if d else '0'})"
    return f"**{s}**" if d < 0 else s


def grid(head: list[str], rows: list[list[str]]) -> str:
    line = lambda x: "| " + " | ".join(x) + " |"
    return "\n".join([line(head), line(["---"] * len(head)), *map(line, rows)]) + "\n"


def about(val: Val) -> str:
    n = len(clusters(val.group))
    return (f"val 第 {val.version} 版，{len(val.group)} 張。誤差＝兩端點取大 ÷ 槳長；失敗＝漏抓、誤差 >{M.BAD}%、超出容忍、角度 >{M.TILT}°，中一項就算，同一張只算一次。"
            f"嚴重＝影格號連續的 {M.SPAN} 幀裡有 {M.ROW} 張以上失敗，數的是其中失敗的張數；標註要夠密才量得到，共 {n} 張圖。"
            "超出容忍＝扣掉標註本來就有的誤差（沿槳往內 4%、往外 3%、垂直 3%）後還有剩。大錯＝只看漏抓與誤差 >10%，是 2026-12-31 以前的「失敗」。"
            "所有指標都是越低越好（↓）。「—」是這個模型沒跑過，或這組的圖不夠密，量不到嚴重。\n")


def full(val: Val, names: list[str]) -> str:
    """完整大表。"""
    seen = models.table()
    label = lambda n: n + ("（練過 val）" if seen.get(n, {}).get("練過val") else "")
    got = {n: score(val, n) for n in names}
    out = ["## 全部的圖\n", grid(["模型", *(f"{m} ↓" for m in (*METRICS, TOTAL))], [[label(n), *(number(m, got[n].get((m, ALL))) for m in (*METRICS, TOTAL))] for n in names])]
    for m in METRICS:
        out += [f"## 各組：{m} ↓\n", grid(["模型", *(f"{g}（{val.size(g)}）" for g in (ALL, *val.weight))], [[label(n), *(number(m, got[n].get((m, g))) for g in (ALL, *val.weight))] for n in names])]
    return "\n".join(out)


def pair(name: str, baseline: str) -> str:
    """這個模型要跟哪一個比：baseline 是單一模型就用它，是組名就找同一個 seed。"""
    names = models.known(DATA)
    if baseline in names:
        return baseline
    models.expand(DATA, baseline)  # 打錯名稱會停在這裡
    same = f"{baseline}_s{models.seed(name)}"
    if same not in names:
        raise SystemExit(f"{name} 配不到 {baseline} 的同一個 seed。請用 --baseline 指定單一模型，例如 {models.expand(DATA, baseline)[0]}")
    return same


def view(val: Val, baseline: str, wanted: list[str], groups: list[str] | None = None, metrics: list[str] | None = None) -> str:
    """一個 baseline，多個模型。不指定組與指標時，先列全部的圖，再列各組失敗數。"""
    groups = [ALL if g == "all" else g for g in groups] if groups else None
    if odd := (set(groups or ()) - {ALL, *val.weight}) | (set(metrics or ()) - set(METRICS)):
        raise SystemExit(f"沒有 {'、'.join(sorted(odd))}。組：all、{'、'.join(val.weight)}；指標：{'、'.join(METRICS)}")
    names = [n for x in wanted for n in models.expand(DATA, x)]
    base = {n: pair(n, baseline) for n in names}
    seen = models.table()
    if hit := [b for b in set(base.values()) if seen.get(b, {}).get("練過val")]:
        raise SystemExit(f"{hit[0]} 練過 val 的圖，不能當 baseline")
    names = [n for n in names if n != base[n]]
    if not names:
        raise SystemExit("沒有別的模型可以比")
    got = {n: score(val, n) for n in {*names, *base.values()}}

    def rows(cols: list[tuple[str, str]]) -> list[list[str]]:
        out = []
        for n in names:
            if seen.get(n, {}).get("練過val"):  # 分數不能和別人比，不算差值
                out.append([n + "（練過 val）", *(number(c[0], got[n].get(c)) for c in cols)])
            else:
                out.append([n, *(against(c[0], got[n].get(c), got[base[n]].get(c)) for c in cols)])
        return out

    same = len(set(base.values())) > 1
    out = [f"baseline：`{baseline}`{'（同一個 seed 相比）' if same else ''}\n"]
    if groups or metrics:
        gs, ms = groups or [ALL], metrics or ["失敗"]
        for m in ms:
            cols = [(m, g) for g in gs]
            out.append(grid([f"{m} ↓", *(f"{g}（{val.size(g)}）" for g in gs)], rows(cols)))
    else:
        cols = [(m, ALL) for m in METRICS]
        out.append(grid(["模型", *(f"{m} ↓" for m in METRICS)], rows(cols)))
        cols = [("失敗", g) for g in val.weight]
        out.append(grid(["失敗 ↓", *(f"{g}（{val.size(g)}）" for g in val.weight)], rows(cols)))
    return "\n".join(out)


def save(name: str, text: str) -> None:
    f = Path("tmp/val") / f"{name}.md"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text, encoding="utf-8", newline="\n")
    print(f.resolve().as_posix())


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", metavar="實驗編號或模型")
    ap.add_argument("--baseline")
    ap.add_argument("--version", type=int)
    a = ap.parse_args(argv)
    a.exp = load_experiment(a.names[0]) if len(a.names) == 1 and re.fullmatch(r"E-\d+", a.names[0]) else None
    if a.names and not a.exp and not a.baseline:
        ap.error("比較模型要用 --baseline 指定跟誰比")
    if a.exp and not a.exp.views:
        raise SystemExit(f"{a.names[0]} 的 experiment.toml 沒有 [views]")
    return a


def used(a: argparse.Namespace) -> list[str]:
    """這次要看哪些模型。"""
    if not a.names:
        return []  # 完整大表只列已有的，不替所有模型補跑
    groups = [(v.models, a.baseline or v.baseline) for v in a.exp.views.values()] if a.exp else [(a.names, a.baseline)]
    names = [n for ms, _ in groups for m in ms for n in models.expand(DATA, m)]
    return list(dict.fromkeys(names + [pair(n, b) for ms, b in groups for m in ms for n in models.expand(DATA, m)]))


def main(a: argparse.Namespace) -> None:
    val = load(a.version)
    ensure(val, used(a))
    if not a.names:
        names = [n for n in models.known(DATA) if (models.VAL / f"predictions/{n}.csv").exists()]
        first, rest = [n for n in names if not models.halfway(n)], [n for n in names if models.halfway(n)]
        save("all", f"# val 完整大表\n{about(val)}\n中途輪次的權重在 `all_epochs.md`。\n\n{full(val, first)}")
        save("all_epochs", f"# val 完整大表：中途輪次\n{about(val)}\n{full(val, rest)}")
    elif a.exp:
        parts = [f"## {k}\n{view(val, a.baseline or v.baseline, v.models, v.groups, v.metrics)}" for k, v in a.exp.views.items()]
        save(a.exp.id, f"# {a.exp.folder.name}\n{about(val)}括號是和 baseline 的差，**粗體**是變好。\n\n" + "\n".join(parts))
    else:
        save("custom", f"# 模型比較\n{about(val)}括號是和 baseline 的差，**粗體**是變好。\n\n{view(val, a.baseline, a.names)}")


if __name__ == "__main__":
    main(parse())
