"""訓練前預覽一個實驗。用法: python tools/run.py preview E-20

印出每組和對照差在哪，再畫出實驗自己寫的 transform「加之前｜加之後」（只動到前後幀的，三幀疊成彩色畫），存到 tmp/preview/<實驗>/。不訓練、不用 GPU。"""
import os
import random
import sys

import cv2
import numpy as np

from experiment import Experiment, Group, differences, load_experiment, show
from utils import dataset, preview, transforms

DATA = os.environ["DB_DATA"]


def explain(exp: Experiment) -> None:
    for g in exp.groups.values():
        n = len(dataset.listing(DATA, g.data, exp.datasets))
        print(f"\n[{g.name}] {g.data}（{n:,} 張／輪），{f'{g.epochs} 輪' if g.epochs else f'更新 {g.steps:,} 次'}，{'從 ' + g.base + ' 續練' if g.base else '從頭練'}，seed {g.seeds}{f'；直接用 {g.use}，不重練' if g.use else ''}")
        if not g.control:
            print("  對照組\n" + "\n".join(f"  {i}. {show(s)}" for i, s in enumerate(g.chain, 1)))
            continue
        diff = differences(g, exp.groups[g.control])
        print(f"  和「{g.control}」的差別：" + ("；".join(diff) or "沒有差別"))
        if len(diff) != 1:
            print("  注意：差別不是剛好一項，結果無法歸因")


def before_after(ds, g: Group, exp: Experiment, n: int) -> list[np.ndarray]:
    """跑這組的 transform，在實驗自己寫的那一步前後各留一份。只留真的有改到的槳。"""
    chain = transforms.build(g.chain, ds, exp.folder)
    own = [i for i, s in enumerate(g.chain) if s["name"].endswith(".py")]
    tiles: list[np.ndarray] = []
    for i in range(len(ds)):
        x = ds.get_image_and_label(i)
        for j, step in enumerate(chain):
            old = transforms.sample(x) if j in own else None
            x = step(x)
            if old is None:
                continue
            seen = x["instances"].keypoints[..., 2] > 0
            for p, ok in zip(old.points, seen):
                a, q = preview.crop(old.image, p.ravel())
                b, _ = preview.crop(x["img"], p.ravel())
                if np.abs(a.astype(int) - b).mean() < 1:
                    continue
                near = np.abs(a[..., 1].astype(int) - b[..., 1]).mean() < 1  # 只改了前後幀：三幀疊成彩色才看得出來
                cut = "" if ok.all() else " (end cut off)"
                for im, word in ((a, "before"), (b, "after")):
                    t = np.ascontiguousarray(im).copy() if near else cv2.cvtColor(im[..., 1], cv2.COLOR_GRAY2BGR)  # 平常只畫當前幀
                    preview.dots(t, q, 8, 2, ok)
                    preview.text(t, word + cut)
                    tiles.append(t)
        if len(tiles) >= 2 * n:
            break
    return tiles[:2 * n]


def main(eid: str) -> None:
    exp = load_experiment(eid)
    explain(exp)
    out = os.path.abspath(f"tmp/preview/{eid}").replace("\\", "/")
    os.makedirs(out, exist_ok=True)
    seen: set[str] = set()
    print()
    for g in exp.groups.values():
        if g.transforms in seen or not any(s["name"].endswith(".py") for s in g.chain):
            continue  # 同一串只畫一次
        seen.add(g.transforms)
        ds = preview.yolo_dataset(out, f"{DATA}/train/hb", dataset.listing(DATA, g.data, exp.datasets), {}, g.seeds[0])
        preview.sheet(f"{out}/{g.transforms}.jpg", before_after(ds, g, exp, 12), 6)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    random.seed(0)
    main(sys.argv[1])
