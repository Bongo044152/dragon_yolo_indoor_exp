"""模型錯在哪幾張圖。用法: python tools/run.py compare 模型 [--group 組]、compare A B [--group 組] [--all]

只給一個模型：列出它失敗的圖，最糟的在前面。存到 tmp/compare/<模型>/：failed.md、failed.jpg（標註、預測）。
給兩個：以 A 為準，看 B 哪些圖變壞、變好。存到 tmp/compare/A_vs_B/：compare.md 是清單，changed.jpg 每三格一組（標註、A、B）。
--group 只看某一組；--all 連兩邊都失敗的也畫。"""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np

import val
from utils import models, preview

DATA = os.environ["DB_DATA"]
SHOW = 40  # 圖最多畫幾列


def word(s: val.Shot) -> str:
    if s.miss:
        return "漏抓（嚴重）" if s.severe else "漏抓"
    why = [w for w, bad in (("嚴重", s.severe), ("誤差>10%", s.big), ("超出容忍", s.excess > 0), (f"角度 {s.angle:.1f}°", s.angle > val.M.TILT)) if bad]
    return f"{s.error:.1f}%" + (f"（{'、'.join(why)}）" if why else "")


def row(v: val.Val, k: val.Key, tag: str, sides: list[tuple[str, np.ndarray | None, val.Shot]]) -> list[np.ndarray]:
    """一張圖的三格：標註、A、B，裁在同一個位置。"""
    im = cv2.cvtColor(cv2.imread(v.image[k])[..., 1], cv2.COLOR_GRAY2BGR)  # 三個通道是前、當前、後一幀，只看當前
    h, w = im.shape[:2]
    fit = np.array([w, h, w, h]) / val.M.SIZE
    true = v.labels[k] * fit
    base, q = preview.crop(im, true)
    scale = val.M.length(q) / val.M.length(true)
    out = []
    for name, p, s in [("label", v.labels[k], None), *sides]:
        t = base.copy()
        if p is not None:
            preview.dots(t, q + (p * fit - true) * scale, 8, 2)
        preview.text(t, f"{tag} {k[1]}" if s is None else f"{name}: {'miss' if s.miss else f'{s.error:.0f}% {s.angle:.1f}deg'}")
        out.append(t)
    return out


def alone(v: val.Val, a: argparse.Namespace) -> None:
    S, p = val.shots(v, a.a), val.predictions(a.a)
    keys = [k for k, g in v.group.items() if k in S and a.group in (None, g)]
    bad = sorted((k for k in keys if S[k].fail), key=lambda k: (-S[k].error, k))
    out = Path(f"tmp/compare/{a.a}")
    out.mkdir(parents=True, exist_ok=True)
    text = [f"# {a.a} 失敗的圖", f"val 第 {v.version} 版{f'，只看 {a.group}' if a.group else ''}，{len(keys)} 張裡失敗 {len(bad)} 張，最糟的在前面。\n",
            val.grid(["組", "圖", "誤差"], [[v.group[k], k[1], word(S[k])] for k in bad])]
    pic = out / "failed.jpg"
    if bad:
        text.append("圖：[failed.jpg](failed.jpg)，每兩格一組：標註、預測" + (f"；只畫前 {SHOW} 張" if len(bad) > SHOW else "") + "。紅＝握把端，藍＝槳尖。")
        preview.sheet(str(pic), [t for i, k in enumerate(bad[:SHOW], 1) for t in row(v, k, str(i), [("pred", p[k], S[k])])], 6)
    else:
        pic.unlink(missing_ok=True)
    (out / "failed.md").write_text("\n".join(text) + "\n", encoding="utf-8", newline="\n")
    print(f"失敗 {len(bad)} 張\n{(out / 'failed.md').resolve().as_posix()}")


def main(a: argparse.Namespace) -> None:
    v = val.load()
    val.ensure(v, [n for n in (a.a, a.b) if n])
    if a.group and a.group not in v.weight:
        raise SystemExit(f"沒有「{a.group}」。可用：{'、'.join(v.weight)}")
    if not a.b:
        return alone(v, a)
    A, B = val.shots(v, a.a), val.shots(v, a.b)
    pa, pb = val.predictions(a.a), val.predictions(a.b)
    keys = [k for k, g in v.group.items() if k in A and k in B and a.group in (None, g)]
    kinds = {"變壞": [k for k in keys if B[k].fail and not A[k].fail], "變好": [k for k in keys if A[k].fail and not B[k].fail], "兩邊都失敗": [k for k in keys if A[k].fail and B[k].fail]}
    for x in kinds.values():
        x.sort(key=lambda k: (list(v.weight).index(v.group[k]), k))
    out = Path(f"tmp/compare/{a.a}_vs_{a.b}")
    out.mkdir(parents=True, exist_ok=True)

    na, nb = (sum(s[k].fail for k in keys) for s in (A, B))
    text = [f"# {a.a} → {a.b}", f"val 第 {v.version} 版{f'，只看 {a.group}' if a.group else ''}，{len(keys)} 張。失敗 {na} → {nb} 張：" + "，".join(f"{t} {len(x)}" for t, x in kinds.items()) + "。\n",
            val.grid(["組", *kinds], [[g, *(str(sum(v.group[k] == g for k in x)) for x in kinds.values())] for g in v.weight if any(v.group[k] == g for x in kinds.values() for k in x)])]
    for t, x in kinds.items():
        if x:
            text += [f"## {t}（{len(x)}）", val.grid(["組", "圖", "A 誤差", "B 誤差"], [[v.group[k], k[1], word(A[k]), word(B[k])] for k in x])]
    todo = [(k, tag) for (t, x), tag in zip(kinds.items(), ("worse", "better", "both")) if t != "兩邊都失敗" or a.all for k in x]
    pic = out / "changed.jpg"
    if todo:
        text.append(f"圖：[changed.jpg](changed.jpg)，每三格一組：標註、A、B" + (f"；共 {len(todo)} 張，只畫前 {SHOW} 張" if len(todo) > SHOW else "") + "。紅＝握把端，藍＝槳尖。")
        preview.sheet(str(pic), [t for k, tag in todo[:SHOW] for t in row(v, k, tag, [("A", pa[k], A[k]), ("B", pb[k], B[k])])], 6)
    else:
        pic.unlink(missing_ok=True)  # 上次留下的
    (out / "compare.md").write_text("\n".join(text) + "\n", encoding="utf-8", newline="\n")
    print(f"失敗 {na} → {nb}：" + "，".join(f"{t} {len(x)}" for t, x in kinds.items()))
    print((out / "compare.md").resolve().as_posix())


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", metavar="A")
    ap.add_argument("b", metavar="B", nargs="?")
    ap.add_argument("--group")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args(argv)
    for n in filter(None, (a.a, a.b)):
        if models.expand(DATA, n) != [n]:
            raise SystemExit(f"{n} 是一組模型，要指定一個，例如 {models.expand(DATA, n)[0]}")
    return a


if __name__ == "__main__":
    main(parse())
