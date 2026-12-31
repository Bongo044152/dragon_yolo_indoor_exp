"""把 experiment.toml 的那串 transforms 接到 Ultralytics 的訓練資料集，取代它內建的增強。"""
from pathlib import Path
from typing import Any

from ultralytics.data.augment import Compose
from ultralytics.data.dataset import YOLODataset

from utils import transforms


class ChainDataset(YOLODataset):
    chain: list[dict[str, Any]]
    folder: Path          # 實驗資料夾，找得到 code/ 裡的 .py
    closed: bool = False  # 最後幾輪，mosaic 已關掉

    def build_transforms(self, hyp: Any) -> Compose:
        last = self.format_class(bbox_format="xywh", normalize=True, return_keypoint=True, batch_idx=True, bgr=0.)
        return Compose([*transforms.build(self.chain, self, self.folder, self.closed), last])

    def close_mosaic(self, hyp: Any) -> None:
        self.closed = True
        self.transforms = self.build_transforms(hyp)


def attach(ds: YOLODataset, chain: list[dict[str, Any]], folder: Path) -> ChainDataset:
    """Ultralytics 建好的資料集，換成照這串 transforms 跑。"""
    ds.__class__ = ChainDataset
    ds.chain, ds.folder = chain, folder
    ds.transforms = ds.build_transforms(None)
    return ds
