---
title: CoTracker3 點追蹤
date: 2026-12-06
status: 無效
decision: D-19
seeds: 不適用（沒有重新訓練）
code: archive/report/cotracker3_t001/run_ct.py, archive/report/cotracker3_t001/run_fit.py
---
## 結論
槳尖追不住：直接追 5～10 幀內漂走，加上槳身擬合後 p95 仍有 69.8%。同一批幀 YOLO 兩端中位只有 1.2%、1.6%。軌跡比較平滑，但不可用。

## 限制
只測 T001 的 149 幀，起點用人工標註，已經是對它有利的條件。
