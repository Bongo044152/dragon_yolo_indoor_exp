"""訓練時對圖做的隨機變化。一組訓練 = 一串 transform，寫在實驗的 experiment.toml，由上往下執行；沒寫的就不做。

自己寫的 transform 是一個普通函式：收一筆 Sample 和設定裡的參數，回傳一筆 Sample。
    {name = "motion_blur", p = 0.3, size = [7, 21]}    → 本檔的 motion_blur(sample, p=0.3, size=[7, 21])
    {name = "code/black_white.py", chance = 0.25}      → 該實驗資料夾裡那個檔案的 apply(sample, chance=0.25)

亂數用內建的 random：訓練有好幾個讀圖程序，Ultralytics 已經替每個程序設好不同的種子。"""
import functools
import importlib.util
import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class Sample:
    image: np.ndarray   # 高×寬×3，uint8。三個通道是前一幀、當前、後一幀的灰階，不是彩色
    points: np.ndarray  # N×2×2，像素座標。每把槳兩點：p1 握把端、p2 槳尖；可能在畫面外


# ---- 自己寫的：Sample → Sample

def motion_blur(s: Sample, p: float, size: list[int]) -> Sample:
    """整張圖往隨機方向糊掉，size 是模糊長度的範圍（像素）。"""
    import albumentations as A
    blur = A.Compose([A.MotionBlur(blur_limit=tuple(size), p=p)])
    blur.set_random_seed(random.getrandbits(32))
    return Sample(blur(image=s.image)["image"], s.points)


def swap_frames(s: Sample, p: float) -> Sample:
    """前後幀對調，等於把動作倒著放。"""
    return Sample(s.image[..., ::-1], s.points) if random.random() < p else s


# ---- Ultralytics 內建的：要拿別張圖，或要一起處理被切掉的槳，所以直接用它的

def mosaic(ds: Any, p: float, close_last: float = 0) -> Any:
    """四張拼一張。close_last：最後幾輪關掉，小於 1 是佔全部輪數的比例，由 build 的 closed 處理。"""
    from ultralytics.data.augment import Mosaic
    return Mosaic(ds, imgsz=ds.imgsz, p=p)


def shift_scale(ds: Any, shift: float, scale: float) -> Any:
    """隨機平移、縮放，並裁成模型的輸入大小。"""
    from ultralytics.data.augment import RandomPerspective
    return RandomPerspective(translate=shift, scale=scale, size=(ds.imgsz, ds.imgsz))


def brightness(ds: Any, gain: float) -> Any:
    """整張圖變亮或變暗。"""
    from ultralytics.data.augment import RandomHSV
    return RandomHSV(hgain=0., sgain=0., vgain=gain)


def flip(ds: Any, p: float) -> Any:
    """左右翻。"""
    from ultralytics.data.augment import RandomFlip
    return RandomFlip(direction="horizontal", p=p, flip_idx=[0, 1])


OURS = {f.__name__: f for f in (motion_blur, swap_frames)}
BUILTIN = {f.__name__: f for f in (mosaic, shift_scale, brightness, flip)}


# ---- 組裝

@functools.lru_cache
def load_apply(path: str) -> Callable[..., Sample]:
    """實驗自己的 transform：該檔案的 apply。"""
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.apply


@dataclass
class Step:
    """把「Sample → Sample」接到 Ultralytics 的資料格式上。只存名稱和參數，才能送進其他讀圖程序。"""
    name: str    # OURS 裡的名稱，或 .py 的完整路徑
    params: dict[str, Any]

    def __call__(self, labels: dict[str, Any]) -> dict[str, Any]:
        s = sample(labels)
        before = s.points.copy()
        out = (OURS.get(self.name) or load_apply(self.name))(s, **self.params)
        if out.image.shape != labels["img"].shape or out.image.dtype != np.uint8:
            raise ValueError(f"{self.name}：圖的大小或型別變了，{out.image.shape} {out.image.dtype}")
        if not np.array_equal(out.points, before):
            raise ValueError(f"{self.name}：移動了端點，目前還不支援")
        labels["img"] = np.ascontiguousarray(out.image)
        return labels


def sample(labels: dict[str, Any]) -> Sample:
    im, ins = labels["img"], labels["instances"]
    if ins.keypoints is None or not len(ins.keypoints):
        return Sample(im, np.zeros((0, 2, 2), np.float32))
    h, w = im.shape[:2]
    return Sample(im, (ins.keypoints[..., :2] * ((w, h) if ins.normalized else 1)).astype(np.float32))


def build(steps: list[dict[str, Any]], ds: Any, folder: Path, closed: bool = False) -> list[Callable[[dict], dict]]:
    """照清單逐個做出來。folder 是實驗資料夾；closed 是最後幾輪、mosaic 已關掉。"""
    out = []
    for step in steps:
        params = dict(step)
        name = params.pop("name")
        if name == "mosaic" and closed:
            continue
        if name in BUILTIN:
            out.append(BUILTIN[name](ds, **params))
        elif name in OURS:
            out.append(Step(name, params))
        elif name.endswith(".py") and (folder / name).exists():
            out.append(Step(str(folder / name), params))
        else:
            raise SystemExit(f"沒有這個 transform：{name}。可用 {'、'.join([*BUILTIN, *OURS])}，或實驗資料夾裡的 .py")
    return out
