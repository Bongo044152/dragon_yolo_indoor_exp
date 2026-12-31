# 每組一考完舊考題，就考新考題並去掉優化器，放到 pack/ 等本機來拿。用法: bash collect.sh run:卡 ...
export WORK="${WORK:?請先設定}" VAULT="${VAULT:?請先設定}"  # 當時主機上的資料夾
cd $WORK/v14; mkdir -p pack
for j in "$@"; do r=${j%%:*}; g=${j##*:}
 until grep -qE "EVALED $r |TRAINERROR $r" queue20.log; do sleep 5; done
 grep -q "TRAINERROR $r" queue20.log && { echo "FAIL $r"; continue; }
 m=""; for e in 288 294 300 306 312 318 324; do m="$m ${r}e$e=runs/$r/weights/epoch$e.pt"; done
 CUDA_VISIBLE_DEVICES=$g python3 exam/predict.py exam/images pack/exam_$r.csv $m 2>&1 | tail -1
 python3 - $r <<'P'
import sys, os
from ultralytics.utils.torch_utils import strip_optimizer
r = sys.argv[1]; os.makedirs(f"pack/{r}", exist_ok=True)
for e in range(288, 325, 6): strip_optimizer(f"runs/{r}/weights/epoch{e}.pt", f"pack/{r}/epoch{e}.pt")
P
 cp runs/$r/args.yaml runs/$r/results.csv pack/$r/; cp $VAULT/backups/rooms/${r}e*.csv $VAULT/backups/rooms/L005_$r.csv pack/; ls pack/${r}e*.csv | wc -l; touch pack/$r.ok; echo "PACKED $r $(date +%T)"
done; echo COLLECTDONE
