"""照 experiment.toml 訓練。用法: python tools/run.py train E-20 [組 ...] [--seed 2] [--batch 8] [--dry | --preview]

不寫組就是全部，不寫 --seed 就是設定裡的每個 seed。已有權重的跳過，寫了 use 的組不練。
練好的權重是 weights/<實驗>_<組>_s<seed>.pt，之後直接 python tools/run.py val <實驗>。
--dry 只印清單與設定。--preview 檢查標註並畫出模型會收到的圖，存到 tmp/preview/<模型>/。兩者都不訓練。
正式訓練前也會檢查標註，有錯就停。圖與重複次數照資料集的 list.csv；增強照 transforms 那一串。"""
import argparse
import math
import os
import random
import shutil
from typing import Any

from experiment import Experiment, Group, load_experiment
from utils import dataset, labels, models, preview

DATA = os.environ["DB_DATA"]
ROOT = f"{DATA}/train/hb"


def settings(g: Group, seed: int, batch: int, n: int) -> dict[str, Any]:
    """增強以外的訓練參數，n 是每輪更新次數。"""
    epochs = g.epochs or round(g.steps / n)
    close = next((s.get("close_last", 0) for s in g.chain if s["name"] == "mosaic"), 0)
    if 0 < close < 1:
        close = max(1, round(epochs * close))
    if g.base:  # 續練：學習率從小的開始，幾乎不暖身
        hyp = dict(optimizer="MuSGD", lr0=.002, lrf=.05, warmup_epochs=.05, warmup_bias_lr=0.)
    else:
        hyp = dict(warmup_epochs=max(.05, 375 / n))
    return dict(epochs=epochs, close_mosaic=close, **hyp, imgsz=960, batch=batch, seed=seed, workers=7, save_period=1, val=False, plots=False, pose=1.2)


def trainer(g: Group, exp: Experiment) -> type:
    from ultralytics.models.yolo.pose import PoseTrainer

    from pipeline import attach

    class Trainer(PoseTrainer):
        def build_dataset(self, img_path: str, mode: str = "train", batch: int | None = None) -> Any:
            ds = super().build_dataset(img_path, mode, batch)
            return attach(ds, g.chain, exp.folder) if mode == "train" else ds

    return Trainer


def one(exp: Experiment, g: Group, seed: int, a: argparse.Namespace) -> None:
    name = exp.model(g.name, seed)
    files = dataset.listing(DATA, g.data, exp.datasets)
    n = math.ceil(len(files) / a.batch)
    cfg = settings(g, seed, a.batch, n)
    base = g.base and g.base.format(seed=seed)
    print(f"\n[{name}] {g.data} 每輪 {len(files):,} 張 {dataset.count(files)}，{n} 次更新 × {cfg['epochs']} 輪；{f'從 {base} 續練' if base else '從頭練'}\n  {cfg}", flush=True)
    if a.dry:
        return

    bad = labels.check(files)
    wrong = labels.report(bad, len(set(files)))
    if a.preview:
        from pipeline import attach
        out = os.path.abspath(f"tmp/preview/{name}").replace("\\", "/")
        os.makedirs(out, exist_ok=True)
        good = [f for f in files if f not in wrong]
        preview.sheet(f"{out}/labels.jpg", [preview.label_tile(f) for f in preview.pick(good, 6, random.Random(seed))], 6)
        preview.model_inputs(out, lambda: attach(preview.yolo_dataset(out, ROOT, good, {}, seed), g.chain, exp.folder))
    if wrong:
        raise SystemExit(f"{len(wrong)} 張標註有錯，先修再訓練，例如 {[os.path.basename(f) for f in wrong[:5]]}。看全部：python tools/run.py check_labels")
    if a.preview:
        return

    from ultralytics import YOLO
    run = f"{DATA}/train/runs/{name}"
    if os.path.exists(run):
        raise SystemExit(f"{run} 已存在但沒有權重，可能上次中斷。確認後先移走再重跑")
    os.makedirs(run)
    yaml = dataset.write(run, ROOT, files)
    model = YOLO(models.weights(DATA, base) if base else "yolo11s-pose.pt")
    model.train(trainer=trainer(g, exp), data=yaml, project=f"{DATA}/train/runs", name=name, exist_ok=True, **cfg)
    shutil.copyfile(f"{run}/weights/last.pt", f"{DATA}/weights/{name}.pt")
    print(f"訓練完成 weights/{name}.pt", flush=True)


def main(a: argparse.Namespace) -> None:
    exp = load_experiment(a.exp)
    if lost := set(a.groups) - set(exp.groups):
        raise SystemExit(f"{a.exp} 沒有 {'、'.join(sorted(lost))}。可用：{'、'.join(exp.groups)}")
    look = a.dry or a.preview
    todo = []
    for g in exp.groups.values():
        if a.groups and g.name not in a.groups:
            continue
        for seed in g.seeds:
            name = exp.model(g.name, seed)
            if a.seed not in (None, seed):
                continue
            if g.use:
                print(f"{g.name} seed {seed}：直接用 {name}，不練")
            elif models.has_weights(DATA, name) and not look:
                print(f"{name}：已有權重，跳過")
            else:
                todo.append((g, seed))
    for g, seed in todo:  # 起始權重要先有，或排在前面一起練
        base = g.base and g.base.format(seed=seed)
        if base and base not in [exp.model(x.name, s) for x, s in todo[:todo.index((g, seed))]]:
            models.weights(DATA, base)
    for g, seed in todo:
        one(exp, g, seed, a)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("exp", metavar="E-xx")
    ap.add_argument("groups", nargs="*", metavar="組")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--batch", type=int, default=16, help="筆電 8GB 顯存只能用 8")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--preview", action="store_true")
    main(ap.parse_args())
