# 等上一輪 → 場景數實驗。用法: bash next20.sh "名稱=房間:seed:卡 ..."（同一張卡的依序跑）
export WORK="${WORK:?請先設定}" VAULT="${VAULT:?請先設定}"  # 當時主機上的資料夾
cd $WORK/v14; L(){ echo "$(date +%T) $*"; }; BK=$VAULT/backups/rooms; mkdir -p $BK deepx
for j in $1; do n=${j%%=*}; IFS=: read rm s g <<< "${j#*=}"; [ -d dsr/$n ] || { mkdir -p dsr; python3 make_rooms.py ds13 dsr/$n $rm $s; }; done; L MADE
[ "$2" = make ] && exit; until grep -q ALLDONE19 queue19.log; do sleep 20; done
one(){ n=${1%%=*}; IFS=: read rm s g <<< "${1#*=}"; export CUDA_VISIBLE_DEVICES=$g; r=${n}_s$s; w=runs/$r/weights
 python3 train_rooms.py $r $s $WORK/v14/dsr/$n $WORK/v14/runs > train_$r.log 2>&1
 [ "$(tail -1 runs/$r/results.csv | cut -d, -f1)" = 332 ] || { L TRAINERROR $r; return; }; L TRAINED $r; mkdir -p $BK/$r; cp runs/$r/args.yaml runs/$r/results.csv $BK/$r/; : > $WORK/vf/list_$r; m=""
 for e in 288 294 300 306 312 318 324; do cp $w/epoch$e.pt $BK/$r/; printf "${r}e$e\t3f\t960\t$WORK/v14/$w/epoch$e.pt\n" >> $WORK/vf/list_$r; m="$m ${r}e$e=$w/epoch$e.pt"; done
 (cd $WORK/vf; python3 eval_val.py list_$r out 1 0 > ev_$r.log 2>&1); python3 deep.py ev/L005.mp4 deepx/L005_$r.csv 560 1860 1 $m > deepx/$r.log 2>&1; cp $WORK/vf/out/${r}e*.csv deepx/L005_$r.csv $BK/; L EVALED $r $(ls $BK/${r}e*.csv | wc -l); }
card(){ for j in $2; do [ "${j##*:}" = $1 ] && one $j; done; }
card 0 "$1" & card 1 "$1" & wait; L ALLDONE20
