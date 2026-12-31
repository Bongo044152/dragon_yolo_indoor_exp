---
title: 第一版端點標註
status: 舊版
count: 902
change: 起點：窗草地與支架室內的人工標註
---
## 內容
窗草地與支架室內，902 張人工標註，三幀灰階版由影片重建。沒有教室。圖不在資料區，但全部包含在 DS-v13 裡。

## 檔案
- `recipe.toml`：用哪些圖（人寫）。`recipe.md`：每支影片幾張、什麼場地；`list.csv`：訓練清單。後兩個由 `python tools/data.py recipe` 產生。
- `code/`：當時產生這版的腳本，讀的是當時的資料夾，不能直接跑，留著查做法：`build_3f.py`。
