# v17 = v15 + 使用者當初丟掉的 46 張片尾；設定同 train_plain.py。用法: bash queue.sh "卡:資料:名稱:seed ..."   每張卡一項
export WORK="${WORK:?請先設定}" VAULT="${VAULT:?請先設定}"  # 當時主機上的資料夾
cd $WORK/v14; L(){ echo "$(date +%T) $*"; }; O=$WORK/vf/out; BK=$VAULT/backups/v17; mkdir -p $O $BK; L START "$*"
one(){ IFS=: read g ds n s <<< "$1"; export CUDA_VISIBLE_DEVICES=$g; r=${n}_s$s
 python3 train_plain.py $r $s $WORK/v14/$ds $WORK/v14/runs > train_$r.log 2>&1
 [ "$(tail -1 runs/$r/results.csv | cut -d, -f1)" = 100 ] || { L TRAINERROR $r; return; }; L TRAINED $r
 mkdir -p $BK/$r; cp runs/$r/args.yaml runs/$r/results.csv $BK/$r/; : > $WORK/vf/list_$r
 for e in 86 88 90 92 94 96 98; do cp runs/$r/weights/epoch$e.pt $BK/$r/; cmp -s $BK/$r/epoch$e.pt runs/$r/weights/epoch$e.pt || L COPYBAD $r $e; printf "$r""e$e\t3f\t960\t$WORK/v14/runs/$r/weights/epoch$e.pt\n" >> $WORK/vf/list_$r; done
 (cd $WORK/vf; python3 eval_val.py list_$r out 1 0 > ev_$r.log 2>&1); L EVALED $r $(ls $O | grep -c "^${r}e"); }
for j in $1; do one $j & done; wait; mkdir -p $BK/val; cp $O/*.csv $BK/val/; L ALLDONE17
