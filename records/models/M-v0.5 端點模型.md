---
title: 端點模型
status: 舊版
dataset: DS-v9
parent: M-v0
change: 改成直接抓兩個端點，新損失設定加動態模糊
evidence: D-01, D-02, E-02
weights: weights/v0.5.pt
missing: 能跑它的程式、重練的方法
---
## 結論
失敗 194 → 98 張。

## 缺什麼
- 原因：權重在 Hugging Face，但輸入是彩色單幀 640，現在的程式只支援三幀灰階 960。
- 怎麼補：要用就照 E-02 的 `code/` 自己寫推論；要重練見 E-02。
