import os; WORK, PERSISTENT = os.environ["WORK"], os.environ["PERSISTENT"]  # 當時主機上的資料夾
import os, shutil
from concurrent.futures import ThreadPoolExecutor
S, D = f"{PERSISTENT}/pts_v9/dataset_pts9", f"{WORK}/dataset_pts9"
jobs = []
for r, _, fs in os.walk(S):
    d = D + r[len(S):]; os.makedirs(d, exist_ok=True)
    jobs += [(f"{r}/{f}", f"{d}/{f}") for f in fs if not f.endswith(".cache")]
def c(j):
    if not (os.path.exists(j[1]) and os.path.getsize(j[1]) == os.path.getsize(j[0])):
        shutil.copyfile(*j)
list(ThreadPoolExecutor(32).map(c, jobs)); print("copied", len(jobs))
