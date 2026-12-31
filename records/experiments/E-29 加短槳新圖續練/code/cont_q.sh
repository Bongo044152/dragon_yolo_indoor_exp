# 租用機依序續練並考試。用法: bash cont_q.sh 名稱:seed:起始權重:FT_NEW[:FT_KEEP[:輪數]] ...（考 1/3、2/3、最後一輪）
export WORK="${WORK:?請先設定}" VAULT="${VAULT:?請先設定}"  # 當時主機上的資料夾
cd $WORK/v14; for j in "$@"; do IFS=: read n s w f k p <<< "$j"; [ -f $n.ok ] && continue
  echo "$(date +%T) START $n" >> q.log; p=${p:-9}; FT_NEW=$f FT_KEEP=$k FT_EP=$p python3 cont.py $n $s $w > $n.log 2>&1
  grep -q "CONTOK $n" $n.log || { echo "$(date +%T) FAILED $n" >> q.log; continue; }
  E="$((p/3)) $((p*2/3)) $p"; [ -f $n.ep ] && p=$(cat $n.ep) && E="$((p-2)) $((p-1)) $p"   # 從頭練：考最後三輪，同 hb
  B=$VAULT/backups/auto/$n; mkdir -p sl/$n; python3 -c "
from ultralytics.utils.torch_utils import strip_optimizer as s
for e in (${E// /,}): s('$B/ep%d.pt'%e,'sl/$n/ep%d.pt'%e)" >> $n.log 2>&1
  M=""; for e in $E; do M="$M ${n}e$e=$WORK/v14/sl/$n/ep$e.pt"; done; rm -f val_$n.csv
  (cd exampack; python3 predict_xy.py val960 ../val_$n.csv $M; python3 predict.py L027.mp4 ../L027_$n.csv $M) > ev_$n.log 2>&1
  cp sl/$n/*.pt val_$n.csv L027_$n.csv $B/; touch $n.ok; echo "$(date +%T) DONE $n" >> q.log; done; echo "$(date +%T) QDONE" >> q.log
