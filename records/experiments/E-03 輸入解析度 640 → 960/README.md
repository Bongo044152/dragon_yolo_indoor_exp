---
title: 輸入解析度 640 → 960
date: 2026-12-04
status: 有效
decision: D-04
dataset: DS-v9
seeds: 2
alias: E0
code: archive/report/results_v10/scripts/exp_imgsz.py, archive/report/results_v10/scripts/run_ac960.sh
missing: 權重與成績檔沒有搬到 Bongo 的筆電，可能還在 Bongo 的電腦，沒確認過
---
## 結論
960 明顯較好：總分中位 3.58 → 2.53，T001 漏抓 3.0% → 1.5%。

## 問題
槳細長，縮到 640 後槳尖可能看不清。提高輸入解析度有沒有用？

## 做法
沿用 E-02 的 AC 設定，只把輸入由 640 改成 960。兩個 seed 各取最後 7 個存檔，看 14 個的最好／中位／最差。

## 過關條件
沒有留下事先訂的條件。

## 結果
960：2.12／2.53／3.61；640：3.03／3.58／4.40。代價是 T001 誤差 >10% 的比例略升。

## 限制
同一次訓練不同 epoch 的 T001 分數在 2.5～7.5 之間跳，挑出來的最好權重有運氣成分。

## 指令
```
python tools/data.py recipe DS-v9      用了哪些圖
```
