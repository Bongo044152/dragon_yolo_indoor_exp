---
title: CoTracker3 點追蹤
date: 2026-12-06
status: 無效
decision: D-19
seeds: 不適用（沒有重新訓練）
code: archive/report/cotracker3_t001/run_ct.py, archive/report/cotracker3_t001/run_fit.py
missing: 追蹤結果的座標檔沒有搬到 Bongo 的筆電，可能還在 Bongo 的電腦，沒確認過
---
## 結論
槳尖追不住：直接追 5～10 幀內漂走，加上槳身擬合後 p95 仍有 69.8%。同一批幀 YOLO 兩端中位只有 1.2%、1.6%。軌跡比較平滑，但不可用。

## 問題
「追蹤點」會不會比「每幀偵測」穩？

## 做法
用人工標註當起點，在 T001 追兩端點。兩種做法：直接追；再加槳身上的支持點做穩健擬合。和同一批幀的 YOLO（960 彩色單幀）比。

## 過關條件
沒有留下事先訂的條件。

## 限制
只測 T001 的 149 幀，起點用人工標註，已經是對它有利的條件。
