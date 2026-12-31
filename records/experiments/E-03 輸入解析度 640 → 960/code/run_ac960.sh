export WORK="${WORK:?請先設定}" PERSISTENT="${PERSISTENT:?請先設定}"  # 當時主機上的資料夾
set -e
cd $WORK
pip install -q --break-system-packages ultralytics==8.4.223 albumentations==2.0.8 > pip.log 2>&1
python3 pcp.py
cat dataset_pts9/data_sigma.yaml
echo "train imgs: $(ls dataset_pts9/images/train | wc -l)"
sed 's/imgsz=640/imgsz=960/' $PERSISTENT/scripts_v9/train_exp2.py > train_ac960.py
python3 -c "from ultralytics import YOLO; YOLO('yolo11s-pose.pt')"
for s in 2 3; do
  python3 train_ac960.py --name pts9n_AC960_s$s --data $WORK/dataset_pts9/data_sigma.yaml --seed $s --pose 1.2 --bright none --blur 7,21,0.3 > train_s$s.log 2>&1 &
  eval P$s=$!
  sleep 60
done
wait $P2; wait $P3
echo TRAIN_DONE
python3 - <<'PY'
import os, shutil
from ultralytics.utils.torch_utils import strip_optimizer
for s in (2, 3):
    r = f"pts9n_AC960_s{s}"; src = f"{os.environ['WORK']}/runs/{r}"; dst = f"{os.environ['PERSISTENT']}/w_keep/{r}"
    os.makedirs(dst, exist_ok=True)
    for e in range(86, 99, 2):
        strip_optimizer(f"{src}/weights/epoch{e}.pt"); shutil.copyfile(f"{src}/weights/epoch{e}.pt", f"{dst}/epoch{e}.pt")
    for f in ("args.yaml", "results.csv"):
        shutil.copyfile(f"{src}/{f}", f"{dst}/{f}")
PY
echo KEPT
sed -e 's/^RUNS, EPS = \["pts9l_AC_s2", "pts9l_AC_s3"\]/RUNS, EPS = ["pts9n_AC960_s2", "pts9n_AC960_s3"]/' -e 's/^SHIFTS, SIZES = .*/SHIFTS, SIZES = [0.0], [960]/' -e 's#{WORK}/out/imgsz.csv#{WORK}/out/ac960.csv#' exp_imgsz.py > eval_ac960.py
python3 eval_ac960.py > eval.log 2>&1
python3 -c "import shutil; shutil.copyfile('$WORK/out/ac960.csv','$PERSISTENT/results_v10/ac960.csv'); shutil.copyfile('$WORK/train_ac960.py','$PERSISTENT/scripts_v9/train_ac960.py')"
echo ALL_DONE
