---
title: 每部影片設張數上限
date: 2026-12-23
status: 有效
decision: D-11
dataset: DS-v13
seeds: 2
alias: cap100、cap50、eq100、eq50
code: archive/analysis/train_cap/make_cap.py, archive/report/cap/score_eq.py
missing: 權重與成績檔沒有搬到 Bongo 的筆電，可能還在 Bongo 的電腦，沒確認過
---
## 結論
更新次數相同時，每部最多 100 張（共 1,238）和全部 1,994 張看不出差別；每部 50 張（共 733）T001 變差。同一部影片多塞圖幾乎沒用。

## 問題
同一部影片的圖很像。每部少放一些，成績會不會變差？

## 做法
DS-v13 每部影片最多 100 張或 50 張，照影格順序平均抽。更新次數和全部 1,994 張練 100 輪相同，所以分別練 160 與 272 輪。
總分 seed 2／3：1,994 張 1.49／1.55，1,238 張 1.47／1.50，733 張 1.53／1.56。

## 過關條件
沒有找到事先寫死的條件。

## 限制
- 第一輪三組都練 100 輪，沒有對齊更新次數，曾誤判成「減量變差」。
- 成績是當時的舊腳本練的，`experiment.toml` 是 2026-12-31 照腳本改寫，沒有重練過。暖身略有不同：當時固定 3 輪，現在照更新次數換算約 4.8 與 8.2 輪。

## 指令
```
python tools/run.py preview E-21        每組差在哪
python tools/data.py recipe DS-v13       用了哪些圖
```
