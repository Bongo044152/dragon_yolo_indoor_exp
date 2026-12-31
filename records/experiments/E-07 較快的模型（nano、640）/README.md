---
title: 較快的模型（nano、640）
date: 2026-12-08
status: 有效
decision: D-20
dataset: DS-v9
seeds: 2
alias: E6n、E7
missing: 640 那組的權重、逐張成績
---
## 結論
yolo11n 960 比 yolo11s 640 又快又準，是輕量版的首選。

## 問題
要在 CPU 上跑得快，該換小模型還是降解析度？

## 做法
兩條路都用三幀灰階、前後幀對調的設定重練：yolo11n 960、yolo11s 640，各兩個 seed。速度在 i5-13500 上用 6 個大核量。

## 過關條件
沒有留下事先訂的條件。

## 結果
| | 總分 | CPU 幀/秒（6 核） |
|---|---|---|
| yolo11s 960 | 1.50／1.64／2.00 | 16.1 |
| yolo11n 960 | 1.62／1.83／2.06 | 36.9 |
| yolo11s 640 | 1.78／1.96／2.07 | 29.1 |

## 限制
訓練環境不同（torch 2.11），沒有在同環境重訓 yolo11s 對照。

## 缺什麼
- 原因：圖都在，但 `src/train.py` 只支援三幀灰階、960、YOLO11s、兩個端點，不能指定 yolo11n 或 640。權重只留下 v1 與 v1lite。
- 怎麼補：讓 `experiment.toml` 可以指定模型大小與輸入大小，再重練；當時的成績請 Bongo 在自己的電腦找。

## 指令
```
python tools/run.py val v1lite --baseline v1     輕量版和標準版比
python tools/data.py recipe DS-v9      用了哪些圖
```
