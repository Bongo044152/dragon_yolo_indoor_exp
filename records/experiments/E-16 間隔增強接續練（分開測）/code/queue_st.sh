# 兩組各一張卡：stride 對 ctrl，seed $1；起點 g_s2 epoch154
export WORK="${WORK:?請先設定}" VAULT="${VAULT:?請先設定}"  # 當時主機上的資料夾
cd $WORK/g; L(){ echo "$(date +%T) $*"; }; V=$WORK/v14; W=$WORK/g/runs/g_s2/weights/epoch154.pt; S=$1; E="20 22 24 26 28"; O=$WORK/g/evst; B=$VAULT/backups/stride2; mkdir -p $O/deep $O/gi $B; L START s$S
one(){ g=$1; export CUDA_VISIBLE_DEVICES=$2; n=${g}_s$S; python3 ft.py $g $S $W $WORK/g/ds16 $WORK/g/runs > train_$n.log 2>&1
 [ "$(tail -1 runs/$n/results.csv | cut -d, -f1)" = 30 ] || { L TRAINERROR $n; return; }; L TRAINED $n
 mkdir -p $B/$n; cp runs/$n/args.yaml runs/$n/results.csv $B/$n/; for e in $E; do cp runs/$n/weights/epoch$e.pt $B/$n/; cmp -s $B/$n/epoch$e.pt runs/$n/weights/epoch$e.pt || L COPYBAD $n $e; done
 p=$([ $g = stride ] && echo s || echo c); m=""; for e in $E; do m="$m $p${S}e$e=$WORK/g/runs/$n/weights/epoch$e.pt"; done; cd $V
 python3 ev/evaluate.py val ds ev $O/val $m; python3 ev/evaluate.py val b06 b06/ev $O/b06 $m; for k in L005 L051; do python3 ev/evaluate.py val extra_$k extra_$k/ev $O/$k $m; done
 python3 deep.py ev/L005.mp4 $O/deep/L005_$p$S.csv 560 1860 1 $m; python3 deep.py ev/L051.mp4 $O/deep/L051_$p$S.csv 1 400 1 $m
 for v in L030_start L018_start L052_start; do python3 deep.py fin/$v.mp4 $O/deep/${v}_$p$S.csv 1 1800 1 $m; done
 cd $WORK/g; A0=300 B0=2100 python3 infer.py $V/ev/L051.mp4 L051_track.csv $O/gi/$p$S.csv 900 1500 $p${S}e28=$WORK/g/runs/$n/weights/epoch28.pt; L EVALED $n; }
one stride 0 > ev_stride$S.log 2>&1 & one ctrl 1 > ev_ctrl$S.log 2>&1 & wait
cp *.py queue_st.sh ev_*$S.log $B/; cp -r $O $B/; L "ALLDONEST s$S EVALED $(cat ev_stride$S.log ev_ctrl$S.log | grep -c EVALED) ERR $(cat ev_stride$S.log ev_ctrl$S.log train_*_s$S.log | grep -c Traceback)"
