---
title: 人工標註的底子
status: 使用中
count: 1,994
change: 加網路影片 3～7 的新標註 269 張
effect: 總分中位 1.61 → 1.55，T001、H01 沒有誤差 >5% 的畫面
evidence: E-10
parent: DS-v12
---
## 內容
v12 加網路影片 3～7 的新標註 269 張。1,994 張人工標註，是後來所有訓練的人工部分。

## 檔案
- `recipe.toml`：用哪些圖（人寫）。`recipe.md`：每支影片幾張、什麼場地；`list.csv`：訓練清單。後兩個由 `python tools/data.py recipe` 產生。
- `code/`：當時產生這版的腳本，讀的是當時的資料夾，不能直接跑，留著查做法：`build_v13.py`。
