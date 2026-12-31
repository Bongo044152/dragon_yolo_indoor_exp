#!/bin/bash
export WORK="${WORK:?請先設定}" PERSISTENT="${PERSISTENT:?請先設定}"  # 當時主機上的資料夾
# E2（bgr=0）與 E5（bgr=0.5）補 seed 1、4。每輪同一個 seed 的 E2、E5 並行，跑完就存權重、評估、數漏抓。
set -e
trap 'echo FAILED' ERR
cd $WORK
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
yolo settings sync=False > /dev/null
python3 -c "from ultralytics import YOLO; YOLO('yolo11s-pose.pt')"
echo "train imgs: $(ls dataset_3f/images/train | wc -l)"
cat > train_var.py <<'PY'
import os, sys

import albumentations as A
from ultralytics import YOLO

name, data, seed, bgr = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
YOLO("yolo11s-pose.pt").train(
    data=data, imgsz=960, epochs=100, batch=16, seed=seed, workers=5, save_period=2, project=f"{os.environ['WORK']}/runs",
    name=name, exist_ok=True, pose=1.2, flipud=0.0, hsv_h=0.0, hsv_s=0.0, bgr=bgr,
    augmentations=[A.MotionBlur(blur_limit=(7, 21), p=0.3)])
PY
mkdir -p out w
for s in 1 4; do
  python3 train_var.py pts9p_3f960_s$s $WORK/dataset_3f/data_sigma.yaml $s 0.0 > train_e2_s$s.log 2>&1 &
  A=$!
  sleep 60
  python3 train_var.py pts9s_swap960_s$s $WORK/dataset_3f/data_sigma.yaml $s 0.5 > train_e5_s$s.log 2>&1 &
  B=$!
  wait $A; wait $B
  echo TRAIN_DONE s$s
  python3 - $s <<'PY'
import os, shutil, sys
from ultralytics.utils.torch_utils import strip_optimizer
for r in (f"pts9p_3f960_s{sys.argv[1]}", f"pts9s_swap960_s{sys.argv[1]}"):
    src, dst = f"{os.environ['WORK']}/runs/{r}", f"{os.environ['PERSISTENT']}/w_keep/{r}"
    os.makedirs(dst, exist_ok=True)
    for e in range(86, 99, 2):
        strip_optimizer(f"{src}/weights/epoch{e}.pt"); shutil.copyfile(f"{src}/weights/epoch{e}.pt", f"{dst}/epoch{e}.pt")
    for f in ("args.yaml", "results.csv"):
        shutil.copyfile(f"{src}/{f}", f"{dst}/{f}")
    shutil.rmtree(f"{src}/weights")
PY
  echo KEPT s$s
  sed -e "s/^RUNS, EPS = \[\"pts9l_AC_s2\", \"pts9l_AC_s3\"\]/RUNS, EPS = [\"pts9p_3f960_s$s\", \"pts9s_swap960_s$s\"]/" \
      -e 's/^SHIFTS, SIZES = .*/SHIFTS, SIZES = [0.0], [960]/' \
      -e "s#{WORK}/out/imgsz.csv#{WORK}/out/seed$s.csv#" \
      -e 's#a = cv2.imread(im);#a = cv2.imread(WORK + "/eval_3f/" + os.path.basename(im)[:-4] + ".png");#' exp_imgsz.py > eval_s$s.py
  python3 eval_s$s.py > eval_s$s.log 2>&1
  sed -e 's/^RUNS = .*/RUNS = {"E2": "pts9p_3f960", "E5": "pts9s_swap960"}/' -e "s/for seed in (2, 3):/for seed in ($s,):/" \
      -e "s#miss_all_ckpt.csv#miss_seed$s.csv#" miss_all_ckpt.py > miss_s$s.py
  python3 miss_s$s.py > miss_s$s.log 2>&1
  python3 -c "import shutil; [shutil.copyfile(f'$WORK/out/{n}.csv', f'$PERSISTENT/results_v10/{n}.csv') for n in ('seed$s', 'miss_seed$s')]"
  echo ROUND_DONE s$s
done
echo ALL_DONE
