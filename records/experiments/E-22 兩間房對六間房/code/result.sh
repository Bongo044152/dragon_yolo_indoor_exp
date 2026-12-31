# 場景數實驗計分：把成績複製到各計分腳本讀的資料夾，再各算一次
cd "$(dirname "$0")/../.."; B=report/rooms/bk
cp $B/r[26]*e*.csv report/val_full/; cp $B/exam_r*.csv report/exam/pred/; cp $B/L005_r*.csv report/L005rec/deepx/
R="r2GR=r2GR:2 r2PQ=r2PQ:3 r2PR=r2PR:4 r2GP=r2GP:5 r6a=r6a:2 r6b=r6b:3 r6c=r6c:4 r6d=r6d:5"
.venv/bin/python analysis/metric/full_val.py $R > report/rooms/val.txt 2>&1 &
.venv/bin/python -W ignore analysis/metric/exam_val.py r2GR r2PQ r2PR r2GP r6a r6b r6c r6d > report/rooms/exam.txt 2>&1 &
.venv/bin/python -W ignore analysis/metric/l005_full.py > report/rooms/l005.txt 2>&1 &
wait
cat report/rooms/exam.txt; grep -E "版本|r2|r6" report/rooms/l005.txt; head -40 report/rooms/val.txt
