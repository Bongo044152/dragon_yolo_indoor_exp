"""畫槳、裁切、拼圖，以及訓練前的預覽。顏色固定：紅 = 握把端 p1，藍 = 槳尖 p2。"""
import os
import random
from collections.abc import Callable, Sequence
from typing import Any

import cv2
import numpy as np

from utils import dataset, labels


def trail(im: np.ndarray, old: list[tuple[int, np.ndarray]], n: int = 25) -> None:
    """在畫面上疊殘影。old：[(幾幀前, 四個座標)]，由舊到新；n 幀後完全淡掉。"""
    h, w = im.shape[:2]
    p = np.array([q for _, q in old]).reshape(-1, 2)
    x0, y0 = np.clip(p.min(0).astype(int) - 8, 0, [w - 1, h - 1])
    x1, y1 = np.clip(p.max(0).astype(int) + 8, 1, [w, h])
    if x1 <= x0 or y1 <= y0:
        return
    k = np.zeros((y1 - y0, x1 - x0), np.uint8)
    for age, q in old:
        cv2.line(k, (int(q[0] - x0), int(q[1] - y0)), (int(q[2] - x0), int(q[3] - y0)), int(255 * (n - age) / n), 3, cv2.LINE_AA)
    al = (k.astype(np.float32) / 255)[..., None]
    im[y0:y1, x0:x1] = (im[y0:y1, x0:x1] * (1 - al) + np.array([0, 255, 255], np.float32) * al).astype(np.uint8)


def dots(im: np.ndarray, q: np.ndarray, r: int = 7, fill: int = -1, seen: Sequence[bool] = (True, True)) -> None:
    """畫兩端點。seen：兩端各自看不看得見；訓練時被裁出畫面的端點，座標會被夾到邊界，是假位置，不畫。"""
    for k, c, ok in ((0, (0, 0, 255), seen[0]), (2, (255, 0, 0), seen[1])):
        if ok:
            cv2.circle(im, (int(q[k]), int(q[k + 1])), r, c, fill)


def crop(im: np.ndarray, q: Sequence[float] | np.ndarray, size: int = 300) -> tuple[np.ndarray, np.ndarray]:
    """以槳為中心裁一塊正方形，放大到 size，回傳 (圖, 新座標)。"""
    h, w = im.shape[:2]
    q = np.asarray(q, float)
    r = int(min(max(.8 * np.hypot(q[2] - q[0], q[3] - q[1]), 50), min(h, w) // 2))
    x0 = int(np.clip((q[0] + q[2]) / 2 - r, 0, w - 2 * r))
    y0 = int(np.clip((q[1] + q[3]) / 2 - r, 0, h - 2 * r))
    s = size / (2 * r)
    return cv2.resize(im[y0:y0 + 2 * r, x0:x0 + 2 * r], (size, size)), (q - [x0, y0] * 2) * s


def text(im: np.ndarray, s: str, size: float = .45) -> None:
    """左上角寫字，只能用英文。"""
    for c, t in ((0, 3), (255, 1)):
        cv2.putText(im, s, (6, int(40 * size)), 0, size, (c, c, c), t * max(1, round(size * 1.5)), cv2.LINE_AA)


def sheet(path: str, tiles: list[np.ndarray], cols: int) -> None:
    """同樣大小的小圖拼成一張。"""
    if not tiles:
        return
    tiles = tiles + [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
    im = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imencode(".jpg", im, [1, 90])[1].tofile(path)  # cv2.imwrite 在 Windows 寫不了中文檔名
    print(f"預覽 {os.path.abspath(path)}", flush=True)


def label_tile(f: str) -> np.ndarray:
    """原圖的當前幀，圈出標註的兩端點，左上是檔名。"""
    im = cv2.imread(f)
    h, w = im.shape[:2]
    a, q = crop(cv2.cvtColor(im[..., 1], cv2.COLOR_GRAY2BGR), np.array(labels.ends(f)) * [w, h, w, h])
    dots(a, q, 8, 2)
    text(a, os.path.splitext(os.path.basename(f))[0])
    return a


def pick(files: list[str], n: int, rng: random.Random) -> list[str]:
    """每一種圖各抽 n 張。"""
    files = sorted(set(files))
    out: list[str] = []
    for k in sorted(set(map(dataset.kind, files))):
        same = [f for f in files if dataset.kind(f) == k]
        out += rng.sample(same, min(n, len(same)))
    return out


def yolo_dataset(folder: str, root: str, files: list[str], cfg: dict[str, Any], seed: int) -> Any:
    """抽 300 張建 Ultralytics 的訓練資料集，不載入模型、不用 GPU。"""
    import torch
    from ultralytics.cfg import get_cfg
    from ultralytics.data import build, utils as data_utils
    from ultralytics.data import dataset as yolo
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    files = random.sample(files, min(300, len(files)))  # 清單照比例抽，拼圖也從這裡面挑
    yaml = dataset.write(folder, root, files)
    yolo.save_dataset_cache_file = lambda prefix, path, x, version: x.update(version=version)  # 不要在訓練資料夾留下只有 300 張的快取
    hyp = get_cfg(overrides={"task": "pose", "imgsz": 960, "batch": 16, **cfg})
    ds = build.build_yolo_dataset(hyp, f"{folder}/list.txt", hyp.batch, data_utils.check_det_dataset(yaml), mode="train", stride=32)
    for i in range(min(100, len(ds))):  # 拼圖只從最近讀過的圖裡挑，先讀一些
        ds.load_image(i)
    return ds


def model_inputs(folder: str, make: Callable[[], Any], n: int = 12) -> None:
    """真的走一次訓練的資料流程，畫出模型會收到的圖：inputs.jpg 有拼圖，inputs_last.jpg 是最後幾輪關掉拼圖後。

    make 建立訓練資料集。三個通道是前、當前、後一幀，所以會動的地方有彩色邊。不載入模型、不用 GPU。"""
    ds = make()
    for name in ("inputs", "inputs_last"):
        if name == "inputs_last":
            ds.close_mosaic(None)
        for i in range(min(100, len(ds))):  # 拼圖只從最近讀過的圖裡挑，先讀一些
            ds.load_image(i)
        tiles = []
        for i in range(min(n, len(ds))):
            x = ds[i]
            im = np.ascontiguousarray(x["img"].numpy().transpose(1, 2, 0))
            for k in x["keypoints"].numpy().reshape(-1, 2, 3):
                dots(im, (k[:, :2] * im.shape[1::-1]).ravel(), 9, 2, k[:, 2] > 0)
            tiles.append(cv2.resize(im, (480, 480), interpolation=cv2.INTER_AREA))
        sheet(f"{folder}/{name}.jpg", tiles, 4)
