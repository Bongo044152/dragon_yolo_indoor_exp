"""檢查標註：兩端點在不在、有沒有重複或多點、有沒有超出畫面；p1 在 p2 下方等可疑的出圖給人看。

用法: python tools/run.py check_labels [圖片資料夾 ...]     預設查 train/hb 的全部訓練圖
結果在 tmp/labels/：problems.csv 列出每一張，doubts.jpg 是可疑的圖。可疑不等於錯，不會自動修改標註。"""
import collections
import csv
import glob
import os
import re
import sys

from utils import labels, preview

EACH = 5  # 每支影片最多出幾張

if __name__ == "__main__":
    folders = sys.argv[1:] or [f"{os.environ['DB_DATA']}/train/hb/images/{p}" for p in ("train", "new")]
    files = [f.replace("\\", "/") for d in folders for f in sorted(glob.glob(f"{d}/*.jpg"))]
    if not files:
        sys.exit(f"找不到 jpg：{folders}")
    bad = labels.check(files)
    images = {labels.path(f) for f in files}
    extra = [t for d in {os.path.dirname(x) for x in images} for t in glob.glob(f"{d}/*.txt") if t.replace("\\", "/") not in images]
    wrong = labels.report(bad, len(files))
    if extra:
        print(f"有標註但沒有圖：{len(extra)} 個，例如 {os.path.basename(extra[0])}")
    os.makedirs("tmp/labels", exist_ok=True)
    with open("tmp/labels/problems.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["圖片", "問題", "p1 比 p2 低多少（畫面高的 %）"])
        low = {f: (lambda q: q[1] - q[3])(labels.ends(f)) for f in bad if f not in wrong}
        order = sorted(bad, key=lambda f: -low.get(f, 9))
        w.writerows([os.path.basename(f), "、".join(bad[f]), f"{100 * low[f]:.1f}" if f in low else ""] for f in order)
    doubt = [f for f in order if f not in wrong]
    if doubt:
        by_video: dict[str, list[str]] = collections.defaultdict(list)
        for f in doubt:
            by_video[re.sub(r"^[a-z]\d*_|(_\d+){1,2}\.jpg$", "", os.path.basename(f))].append(f)
        show = [f for v in sorted(by_video) for f in by_video[v][:EACH]]
        print("可疑的分布：" + "、".join(f"{v} {len(x)}" for v, x in sorted(by_video.items(), key=lambda x: -len(x[1]))) + f"。每支影片挑最嚴重的 {EACH} 張出圖")
        preview.sheet("tmp/labels/doubts.jpg", [preview.label_tile(f) for f in show], 10)
    sys.exit(1 if wrong or extra else 0)
