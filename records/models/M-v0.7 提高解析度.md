---
title: 提高解析度
status: 舊版
dataset: DS-v9
parent: M-v0.5
change: 輸入 640 → 960
evidence: D-04, E-03
weights: weights/v0.7.pt
missing: 能跑它的程式、重練的方法
---
## 結論
失敗 98 → 59 張。

## 缺什麼
- 原因：權重在 Hugging Face，但輸入是彩色單幀 960，現在的程式只支援三幀灰階 960。
- 怎麼補：要用就照 E-03 的 `code/` 自己寫推論；要重練見 E-03。
