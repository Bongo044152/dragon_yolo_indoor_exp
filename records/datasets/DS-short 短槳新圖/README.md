---
title: 短槳新圖
status: 使用中
count: 不重複 874；訓練清單 950
change: 不是新版，是搭配 DS-hb 的補充包：又短又不動、短而在動的槳
effect: L027 漏抓降到 1／15 幀，但兩個 seed 的考題失敗差很多（21 張對 3 張）
evidence: E-29
---
## 內容
補「又短又不動」與「短而在動」的缺口，搭配 DS-hb 續練用。自動標註在動 600（m）、自動標註做成靜止 160（s）、人工在動 38 張各三次（r）、人工做成靜止 76（k）。

## 檔案
- `recipe.toml`：用哪些圖（人寫）。`recipe.md`：每支影片幾張、什麼場地；`list.csv`：訓練清單。後兩個由 `python tools/data.py recipe` 產生。
- `code/`：當時產生這版的腳本，讀的是當時的資料夾，不能直接跑，留著查做法：`build.py`、`short_move.py`。
