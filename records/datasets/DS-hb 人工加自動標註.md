---
title: 人工加自動標註
status: 使用中
count: 不重複 12,343（人工 1,994、自動 9,754、合成靜止 595）；訓練清單 16,331
change: 加自動標註 9,754 張、合成靜止 595 張；人工標註每張重複三次
effect: 靜止片頭與快速回槳同時變好，考題失敗降到 6／5 張
evidence: E-23
parent: DS-v13
path: train/hb/images/train
code: src/train.py, archive/analysis/auto/build.py, archive/analysis/finetune/hb_pack.py
---
## 內容
人工標註每張重複三次（5,982），加自動標註 9,754、合成靜止 595，共 16,331。磁碟上每張只存一份，重複由 src/train.py 建清單時處理。原本是 16,374，少的 43 張是網路影片缺原檔。

## 檔名開頭
h 人工、a 自動、s 合成靜止（三幀相同加雜訊）。
