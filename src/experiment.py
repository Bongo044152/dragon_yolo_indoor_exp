"""讀實驗的 experiment.toml。一個實驗有好幾組，每組可以指定跟誰比（control）。

  seeds                  最上面的是全部共用；某一組只跑部分 seed 就寫在組裡
  data base epochs/steps transforms
                         寫在最上面是預設，寫在組裡就蓋過去。steps 是更新次數，會換算成輪數
  use = "E-29_finetune"  這組直接用別的實驗練好的，不重練；設定仍要寫，才看得出差在哪
  [datasets]             實驗專用的資料組合，寫法同 recipe.toml（見 utils/dataset.py）
  [views.名稱]           看成績時的過濾：baseline、models、groups、metrics（見 src/val.py）"""
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import tomllib
except ImportError:
    import tomli as tomllib

BOOK = Path(__file__).resolve().parent.parent / "records/experiments"


@dataclass(frozen=True)
class Group:
    """一組做法。"""
    name: str
    data: str                       # 資料集編號，例如 DS-hb，或 [datasets] 裡的名稱
    base: str | None                # 起始權重，{seed} 會換成當次的 seed；None = 從頭練
    epochs: int | None              # 輪數，和 steps 二選一
    steps: int | None               # 更新次數
    transforms: str                 # 用哪一串，名稱
    chain: list[dict[str, Any]]     # 那一串的內容
    control: str | None             # 跟哪一組比；None = 自己就是對照
    use: str | None                 # 直接用哪個模型；None = 自己練
    seeds: list[int]


@dataclass(frozen=True)
class View:
    """看成績時的過濾。"""
    baseline: str
    models: list[str]
    groups: list[str] | None = None
    metrics: list[str] | None = None


@dataclass(frozen=True)
class Experiment:
    id: str
    folder: Path
    groups: dict[str, Group]
    datasets: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    views: dict[str, View] = field(default_factory=dict)

    def model(self, group: str, seed: int) -> str:
        """這組這個 seed 的模型名稱，也是權重檔名。"""
        return f"{self.groups[group].use or f'{self.id}_{group}'}_s{seed}"


def load_experiment(eid: str) -> Experiment:
    found = list(BOOK.glob(f"{eid} */experiment.toml"))
    if len(found) != 1:
        raise SystemExit(f"{eid} 沒有 experiment.toml")
    raw = tomllib.loads(found[0].read_text(encoding="utf-8"))
    chains, sets = raw["transforms"], raw.get("datasets", {})
    odd = [n for n in (*raw["groups"], *chains, *sets) if not re.fullmatch(r"[a-z0-9_]+", n)]
    if odd:
        raise SystemExit(f"{eid}：名稱會變成檔名，只能用小寫英文、數字、底線：{odd}")
    groups = {}
    for name, own in raw["groups"].items():
        length = own if {"epochs", "steps"} & set(own) else raw  # 組裡寫了其中一個，就不看上面的
        x = {k: own.get(k, raw.get(k)) for k in ("data", "base", "control", "use", "seeds")} | {k: length.get(k) for k in ("epochs", "steps")}
        chain = own.get("transforms", raw.get("default_transforms"))
        extra = set(own) - set(x) - {"transforms"}
        if extra or chain not in chains or not x["data"] or not x["seeds"] or (x["epochs"] is None) == (x["steps"] is None):
            raise SystemExit(f"{eid} 的「{name}」設定有問題：不認得 {extra or '無'}；transforms = {chain}；data = {x['data']}；seeds = {x['seeds']}；"
                             f"epochs = {x['epochs']}、steps = {x['steps']}（要剛好寫一個）")
        groups[name] = Group(name=name, transforms=chain, chain=chains[chain], **x)
    lost = {g.control for g in groups.values() if g.control} - set(groups)
    if lost:
        raise SystemExit(f"{eid}：沒有這個對照組 {lost}")
    try:
        views = {k: View(**v) for k, v in raw.get("views", {}).items()}
    except TypeError as e:
        raise SystemExit(f"{eid} 的 [views] 要有 baseline、models，可加 groups、metrics：{e}")
    return Experiment(eid, found[0].parent, groups, sets, views)


def show(step: dict[str, Any]) -> str:
    return f"{step['name']}（{'，'.join(f'{k}={v}' for k, v in step.items() if k != 'name')}）"


def differences(a: Group, b: Group) -> list[str]:
    """a 和對照 b 差在哪，一項一行。超過一項就無法歸因。"""
    out = [f"{k}：{getattr(b, k)} → {getattr(a, k)}" for k in ("data", "base", "epochs", "steps") if getattr(a, k) != getattr(b, k)]
    mine, theirs = {s["name"]: s for s in a.chain}, {s["name"]: s for s in b.chain}
    out += [f"多了 {show(s)}" for n, s in mine.items() if n not in theirs]
    out += [f"少了 {show(s)}" for n, s in theirs.items() if n not in mine]
    out += [f"參數不同 {show(theirs[n])} → {show(s)}" for n, s in mine.items() if n in theirs and s != theirs[n]]
    if [n for n in mine if n in theirs] != [n for n in theirs if n in mine]:
        out.append("順序不同")
    return out
