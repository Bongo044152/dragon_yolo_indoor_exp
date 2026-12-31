---
title: 加 136 張靜止與短槳
date: 2026-12-23
status: 有效
decision: D-10
dataset: DS-v15
seeds: 2
alias: v15、add136
code: archive/analysis/pick_new/build_add.py, archive/analysis/train_static/cmp15.py, archive/analysis/train_static/regress.py
missing: 只留下 v1.2 與 v1.2.5 兩個權重，成績在 records/val；其他存檔沒有搬到 Bongo 的筆電，可能還在 Bongo 的電腦，沒確認過
---
## 結論
開頭靜止的漏抓幾乎消失（L030 14.8% → 0.2%），兩個 seed 都穩；但快速回槳變差（L005 划槳段漏抓中位 6.5 → 26.5 幀）。

## 問題
槳在片頭靜止時常漏抓，訓練集裡相鄰幀幾乎不動的圖只佔 0.4%、短槳只佔 1.9%。補上這兩種圖有沒有用？

## 做法
v13 的 1,994 張加上 136 張真實的靜止與短槳圖，共 2,130 張。設定和 v1.2 相同，從頭練 100 輪，兩個 seed 各取最後 7 個存檔。

## 過關條件
沒有留下事先訂的條件。

## 結果
一般考題看不出差別：524 張逐張相減 +0.02%［−0.04, +0.08］。這批訓練出 M-v1.2.5。

## 限制
- 回槳變差只在 L005 看到，另外 8 支影片沒有。
- M-v1.2.5 是看過考題後挑的，數字偏樂觀。

## 指令
```
python tools/run.py val v1.2.5 --baseline v1.2     加 136 張前後比
```
