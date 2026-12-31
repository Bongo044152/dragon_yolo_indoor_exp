export WORK="${WORK:?請先設定}" PERSISTENT="${PERSISTENT:?請先設定}"  # 當時主機上的資料夾
set -e
trap 'echo FAILED' ERR
cd $WORK
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
pip install -q --break-system-packages ultralytics==8.4.223 albumentations==2.0.8 > pip.log 2>&1
yolo settings sync=False > /dev/null
sed 's/imgsz=640/imgsz=960/' $PERSISTENT/scripts_v9/train_exp2.py > train_ac960.py
mkdir -p out
python3 -c "from ultralytics import YOLO; YOLO('yolo11s-pose.pt')"
python3 - <<'PY'
import glob, math, os, shutil
from concurrent.futures import ThreadPoolExecutor
import cv2
S, D, NEW, PAD = f"{os.environ['PERSISTENT']}/pts_v9/dataset_pts9", f"{os.environ['WORK']}/dataset_e3", f"{os.environ['WORK']}/new61", 0.15
jobs = []
for r, _, fs in os.walk(S):
    d = D + r[len(S):]; os.makedirs(d, exist_ok=True)
    jobs += [(f"{r}/{f}", f"{d}/{f}") for f in fs if not f.endswith((".cache", ".yaml"))]
list(ThreadPoolExecutor(32).map(lambda j: shutil.copyfile(*j), jobs))
n = 0
for f in sorted(glob.glob(f"{NEW}/*.pts.txt")):
    stem = os.path.basename(f)[:-8]
    assert not os.path.exists(f"{D}/images/train/{stem}.jpg"), stem
    h, w = cv2.imread(f"{NEW}/{stem}.jpg").shape[:2]
    p = {int(l.split()[0]): (float(l.split()[1]), float(l.split()[2])) for l in open(f).read().strip().splitlines()}
    (x0, y0), (x1, y1) = p[0], p[1]
    L = math.hypot((x1 - x0) * w, (y1 - y0) * h)
    mx, my = PAD * L / w, PAD * L / h
    bx0, bx1 = max(0, min(x0, x1) - mx), min(1, max(x0, x1) + mx)
    by0, by1 = max(0, min(y0, y1) - my), min(1, max(y0, y1) + my)
    shutil.copyfile(f"{NEW}/{stem}.jpg", f"{D}/images/train/{stem}.jpg")
    open(f"{D}/labels/train/{stem}.txt", "w").write(f"0 {(bx0+bx1)/2:.6f} {(by0+by1)/2:.6f} {bx1-bx0:.6f} {by1-by0:.6f} {x0:.6f} {y0:.6f} 2 {x1:.6f} {y1:.6f} 2\n")
    n += 1
open(f"{D}/data_sigma.yaml", "w").write(
    f"path: {D}\nkpt_shape: [2, 3]\nflip_idx: [0, 1]\nnames:\n  0: paddle\ntrain: images/train\nval: images/val\nkpt_oks_sigmas: [0.05, 0.05]\n")
print("added", n, "train", len(os.listdir(f"{D}/images/train")))
PY
for s in 2 3; do
  python3 train_ac960.py --name pts9q_e3_s$s --data $WORK/dataset_e3/data_sigma.yaml --seed $s --pose 1.2 --bright none --blur 7,21,0.3 > train_e3_s$s.log 2>&1 &
  eval P$s=$!
  sleep 60
done
wait $P2; wait $P3
echo TRAIN_DONE
python3 - <<'PY'
import os, shutil
from ultralytics.utils.torch_utils import strip_optimizer
for s in (2, 3):
    r = f"pts9q_e3_s{s}"; src = f"{os.environ['WORK']}/runs/{r}"; dst = f"{os.environ['PERSISTENT']}/w_keep/{r}"
    os.makedirs(dst, exist_ok=True)
    for e in range(86, 99, 2):
        strip_optimizer(f"{src}/weights/epoch{e}.pt"); shutil.copyfile(f"{src}/weights/epoch{e}.pt", f"{dst}/epoch{e}.pt")
    for f in ("args.yaml", "results.csv"):
        shutil.copyfile(f"{src}/{f}", f"{dst}/{f}")
PY
echo KEPT
sed -e 's/^RUNS, EPS = \["pts9l_AC_s2", "pts9l_AC_s3"\]/RUNS, EPS = ["pts9q_e3_s2", "pts9q_e3_s3"]/' -e 's/^SHIFTS, SIZES = .*/SHIFTS, SIZES = [0.0], [960]/' -e 's#{WORK}/out/imgsz.csv#{WORK}/out/e3.csv#' exp_imgsz.py > eval_e3.py
python3 eval_e3.py > eval_e3.log 2>&1
python3 - <<'PY'
import os, shutil
shutil.copyfile(f"{os.environ['WORK']}/out/e3.csv", f"{os.environ['PERSISTENT']}/results_v10/e3.csv")
shutil.copytree(f"{os.environ['WORK']}/new61", f"{os.environ['PERSISTENT']}/pts_v9/new61_e3", dirs_exist_ok=True, copy_function=shutil.copyfile)
shutil.copyfile(f"{os.environ['WORK']}/run_e3.sh", f"{os.environ['PERSISTENT']}/scripts_v9/run_e3.sh")
PY
echo ALL_DONE
