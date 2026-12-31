---
title: 學長姊的方法（重現）
status: 舊版
dataset: DS-v9
change: 起點：框模型加亮度選線
evidence: E-01
weights: weights/v0.pt
missing: 能跑它的程式、重練的方法
---
## 結論
基準線。702 張考題失敗 194 張。

## 缺什麼
- 原因：權重在 Hugging Face，但輸入是彩色單幀，而且只輸出框，現在的程式只支援三幀灰階 960。
- 怎麼補：要用就照 E-01 的 `code/` 自己寫推論；要重練見 E-01。
