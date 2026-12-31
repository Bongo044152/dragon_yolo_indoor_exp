---
title: 輕量版
status: 參考
dataset: DS-v9
parent: M-v1
change: yolo11s 換成 yolo11n
weights: weights/v1lite.pt
evidence: E-07
missing: 重練的方法
---
## 結論
CPU 快約兩倍，準度略差。

## 缺什麼
- 原因：權重可以直接用，但 `src/train.py` 不能指定 yolo11n，所以不能重練。
- 怎麼補：見 E-07。
