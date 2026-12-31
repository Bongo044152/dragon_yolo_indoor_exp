"""拿掉某個場景的消融資料集：從現有的組硬連結一份，略過指定影片。用法: python ablate.py ads 來源組 新組 影片代號開頭..."""
import collections, os, sys

R, S, N = sys.argv[1:4]; X = tuple(sys.argv[4:]); c = collections.Counter()
for d in ("images", "labels"):
    os.makedirs(f"{R}/{N}/{d}/train", exist_ok=True)
    for f in os.scandir(f"{R}/{S}/{d}/train"):
        k = f.name[2:].startswith(X); c[d, "拿掉" if k else "留下"] += 1
        if not k and not os.path.exists(o := f"{R}/{N}/{d}/train/{f.name}"): os.link(f.path, o)
open(f"{R}/{N}/data_sigma.yaml", "w").write(open(f"{R}/{S}/data_sigma.yaml").read()); print("ABLDONE", N, dict(c))
