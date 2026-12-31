"""v13（= ds15 扣掉 add136 那 136 張）每部影片最多 N 張訓練圖，按影格順序平均抽。val 不變。用法: python make_cap.py ds15 add136.tar 輸出目錄 N"""
import collections, glob, os, re, shutil, sys, tarfile
import numpy as np
S, ADD, D, N = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
add = {os.path.basename(n) for n in tarfile.open(ADD).getnames() if "images/train/" in n and n.endswith(".webp")}
V = collections.defaultdict(list)
for f in sorted(glob.glob(f"{S}/images/train/*.webp")):
    if os.path.basename(f) not in add: V[re.sub(r"_\d+\.webp$", "", os.path.basename(f))].append(f)
assert sum(map(len, V.values())) == 1994
for part in ("train", "val"):
    os.makedirs(f"{D}/images/{part}", exist_ok=True); os.makedirs(f"{D}/labels/{part}", exist_ok=True)
pick = [f for l in V.values() for f in (l if len(l) <= N else [l[i] for i in np.linspace(0, len(l) - 1, N).round().astype(int)])]
for part, files in (("train", pick), ("val", sorted(glob.glob(f"{S}/images/val/*.webp")))):
    for f in files:
        name = os.path.basename(f)[:-5]; os.link(f, f"{D}/images/{part}/{name}.webp"); shutil.copy(f"{S}/labels/{part}/{name}.txt", f"{D}/labels/{part}/{name}.txt")
y = open(f"{S}/data_sigma.yaml").read(); y = re.sub(r"(?m)^path:.*\n", "", y)
open(f"{D}/data_sigma.yaml", "w").write(f"path: {os.path.abspath(D)}\n" + y)
print("CAP", N, "train", len(pick), "val", len(glob.glob(f"{D}/images/val/*")), {k: min(len(v), N) for k, v in V.items()})
