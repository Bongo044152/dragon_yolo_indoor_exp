---
title: 損失與增強組合（640）
date: 2026-12-06
status: 有效
decision: D-02
dataset: DS-v9
seeds: 3
alias: AC、A＝動態模糊、B＝亮度、C＝σ＋pose
missing: 彩色訓練圖、大部分組的權重
---
## 結論
σ 0.05 是唯一在三個 seed 都改善一般場景的改動；σ 0.05＋pose 1.2＋動態模糊三者一起在 T001 最穩（漏抓 2.5～3.6%）。pose 1.2 單獨用反而變差。亮度、遮擋、灰階增強都沒有效。

## 問題
哪些損失設定與增強能讓端點更準？尤其是最難的 T001。

## 做法
彩色單幀、640，從頭練 100 輪，在 Ultralytics 預設增強之外逐項加：
- A：動態模糊，機率 0.3、模糊 7～21
- B：亮度，機率 0.5、幅度 0.10～0.35
- C：關鍵點損失 σ 0.05 加 pose 1.2

再測組合 AC、BC、全部一起，以及遮擋（在槳身貼背景色塊）、偶爾變灰階。

## 過關條件
沒有留下事先訂的條件。

## 結果
640 的 AC：總分 3.04／3.58／4.40。推論時改亮度或 imgsz 也沒幫助，1280 會大量漏抓。

## 限制
- σ 的對照（不加任何改動）只有 seed 2，其他 seed 沒有同 seed 的對照。
- `data/scores.csv` 裡另有一組 `pts9m_mix`（seed 1、2），T001 漏抓 0%／2.0%，總分中位 2.83／3.47，比 AC（漏抓 2.5～3.6%，總分中位 3.28～3.94）還低。設定沒有留下紀錄，當時也沒有寫為什麼不用，所以「AC 最穩」只能和其他有紀錄的組比。
- 亮度、遮擋、灰階只在彩色單幀時代、只看 T001 測過。

## 缺什麼
- 原因：輸入是彩色單幀、640，`src/train.py` 只支援三幀灰階、960、YOLO11s、兩個端點。`data/scores.csv` 有大部分組的逐張成績，模型名稱是當時的代號（`pts9l_AC`、`pts9f_AC` 是 AC，`pts9h_sigma` 是只加 σ，`pts9h_pose` 是只加 pose，`pts9f_base` 是不加，`pts9k_all` 是全部一起，其餘查不到對照）；不加增強的對照只有 seed 2。權重只找到 v0.5、E-02_baseline_s2、E-02_sigma_s2 三個。
- 怎麼補：請 Bongo 上傳筆電上的 `yolo_exp/persistent/pts_v9/dataset_pts9`（902 張彩色圖）；要重練就讓 `src/train.py` 支援彩色單幀與輸入大小。

## 指令
```
python "records/experiments/E-02 損失與增強組合（640）/code/score.py" "records/experiments/E-02 損失與增強組合（640）/data/scores.csv"      重算總分
python tools/data.py recipe DS-v9      用了哪些圖
```
