import os; WORK, PERSISTENT = os.environ["WORK"], os.environ["PERSISTENT"]  # 當時主機上的資料夾
import os
import shutil
import sys

from ultralytics.utils.torch_utils import strip_optimizer

r = sys.argv[1]
src, dst = f"{WORK}/runs/{r}", f"{PERSISTENT}/w_keep/{r}"
os.makedirs(dst, exist_ok=True)
for e in range(86, 99, 2):
    strip_optimizer(f"{src}/weights/epoch{e}.pt")
    shutil.copyfile(f"{src}/weights/epoch{e}.pt", f"{dst}/epoch{e}.pt")
for f in ("args.yaml", "results.csv"):
    shutil.copyfile(f"{src}/{f}", f"{dst}/{f}")
shutil.rmtree(f"{src}/weights")
