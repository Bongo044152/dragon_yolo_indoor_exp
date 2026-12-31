---
title: 間隔增強第一次（兩種混在一起）
date: 2026-12-22
status: 不明
decision: D-06
dataset: DS-v13
seeds: 2
alias: v14、ft_A、ft_B
code: archive/analysis/train_static/build_stride.py, archive/analysis/train_static/eval_stride.py
missing: 權重與成績檔沒有搬到 Bongo 的筆電，可能還在 Bongo 的電腦，沒確認過
---
## 結論
不能下結論：隨機間隔與三幀相同混在一起，對照組只評估一個 seed，而且「畫錯 35～58%」是拿舊模型的預測當答案算的，不可靠。

## 問題
靜止和快划時前後幀的差異不同。訓練時隨機改變前後幀的間隔，能不能適應各種速度？

## 做法
訓練時前後幀的距離隨機取 0（三幀相同）、±1、±2、±4。一組從頭練，一組從 v1.2 接著練 30 輪，對照是不加增強、同樣多練 30 輪。

## 過關條件
沒有留下事先訂的條件。

## 結果
從頭練的那組 L005 漏抓 55～220 幀（v1.2 是 33）。接續練的漏抓變少，但「只是多練 30 輪」的對照組在回槳段也一樣少。

## 限制
兩種間隔混在一起、對照不齊、判畫錯的答案有偏，所以分開重做：E-16、E-17。

## 指令
```
python tools/data.py recipe DS-v13      用了哪些圖
```
