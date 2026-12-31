#!/bin/bash
export WORK="${WORK:?請先設定}" PERSISTENT="${PERSISTENT:?請先設定}"  # 當時主機上的資料夾
# E6n（yolo11n、960）與 E7（yolo11s、640），各 seed 2、3；每張卡依序跑一個 n 與一個 s640，跑完存權重後評估。
set -eE
trap 'echo FAILED' ERR
cd $WORK
. venv/bin/activate
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
yolo settings sync=False > /dev/null
python -c "from ultralytics import YOLO; YOLO('yolo11s-pose.pt'); YOLO('yolo11n-pose.pt')"
echo "train imgs: $(ls dataset_3f/images/train | wc -l)"
one() {  # gpu name model imgsz seed
  echo "START $2 gpu$1 $(date +%s)"
  CUDA_VISIBLE_DEVICES=$1 python e6/train_e6.py $2 $3 $4 $5 > e6/train_$2.log 2>&1
  echo "TRAINED $2 $(date +%s)"
  python e6/keep.py $2 > e6/keep_$2.log 2>&1
  echo "KEPT $2"
}
( one 0 pts9t_n960_s2 yolo11n-pose.pt 960 2; one 0 pts9u_s640_s3 yolo11s-pose.pt 640 3 ) &
A=$!
sleep 90
( one 1 pts9u_s640_s2 yolo11s-pose.pt 640 2; one 1 pts9t_n960_s3 yolo11n-pose.pt 960 3 ) &
B=$!
wait $A
wait $B
for cfg in "e6n pts9t_n960 960" "e7 pts9u_s640 640"; do
  read tag run sz <<< "$cfg"
  sed -e "s/^RUNS, EPS = \[\"pts9l_AC_s2\", \"pts9l_AC_s3\"\]/RUNS, EPS = [\"${run}_s2\", \"${run}_s3\"]/" \
      -e "s/^SHIFTS, SIZES = .*/SHIFTS, SIZES = [0.0], [$sz]/" \
      -e "s#{WORK}/out/imgsz.csv#{WORK}/out/$tag.csv#" \
      -e 's#a = cv2.imread(im);#a = cv2.imread(WORK + "/eval_3f/" + os.path.basename(im)[:-4] + ".png");#' persistent/scripts_v9/exp_imgsz.py > e6/eval_$tag.py
  CUDA_VISIBLE_DEVICES=1 python e6/eval_$tag.py > e6/eval_$tag.log 2>&1
  cp out/$tag.csv $PERSISTENT/results_v10/$tag.csv
  echo "EVAL_DONE $tag"
done
echo ALL_DONE
