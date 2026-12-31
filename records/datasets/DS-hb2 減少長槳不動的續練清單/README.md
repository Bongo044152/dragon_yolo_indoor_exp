---
title: 減少長槳不動的續練清單
status: 使用中
count: 訓練清單 15,422
parent: DS-hb
change: 加 DS-short 的 950 張；長槳不動的重複圖由 1,938 張減到 79 張
effect: 兩個 seed 都穩，考題失敗 6／8 張（只加短槳圖是 3／21 張）
evidence: E-34
missing: recipe.toml、圖片清單與挑選規則
---
## 內容
DS-hb 加 DS-short，再拿掉大部分「長槳不動」的重複圖，用來從只練過 DS-hb 的模型（E-23_auto）續練 9 輪。M-v1.5 用它練。

## 缺什麼
- 原因：圖都在 DS-hb 與 DS-short，但不知道拿掉的是哪些「長槳不動」的圖。
- 怎麼補：請 Bongo 從自己的電腦拿清單，做成 `recipe.toml` 後跑 `python tools/data.py recipe`。
