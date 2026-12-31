---
title: 加短槳新圖續練
date: 2026-12-25
status: 不明
decision: D-14
dataset: DS-short
seeds: 2
alias: cs、co、nt、ot、sn、sc、ca_s4、cb_s4
---
## 結論
L027 片頭漏抓由 346／574 降到 1／15 幀，兩個 seed 一致。但 702 張考題的大錯 seed 3 是 3 張、seed 2 是 21 張，最好的 E-29_finetune_short_s3 可能只是運氣。

## 問題
L027 片頭的槳很短又不動，E-23_auto 兩個 seed 各漏掉 346／574 幀（共 1,202 幀）。加短槳的新圖能不能救？

## 做法
新圖 950 張（DS-short）：在動的 714 張（自動 600、手標 114），把同一幀複製三份當靜止的 236 張（自動 160、手標 76）。
從 E-23_auto 續練 9 輪，分別加全部、只加在動的、只加靜止的；另外從頭練一組加在動的。各組設定在 `experiment.toml`。

## 過關條件（事先訂的）
舊紀錄只有從頭練那組寫了：兩個 seed 的 L027 漏抓都變少，L005 片頭 0 大錯，T001、H01、教室不退步。續練的三組沒有找到事先寫死的過關條件。

## 結果
L027 片頭漏抓（1,202 幀，seed 2／3）。L027 還沒有標註，不在 val 表裡：

| 模型 | 漏抓 |
|---|---|
| E-23_auto（起點） | 346／574 |
| 續練，不加新圖 | 153／578 |
| 續練，加全部 | 1／15 |
| 續練，只加在動的 | 75／468 |
| 續練，只加靜止的 | 57（只有 seed 2） |
| 從頭練，加在動的 | 577／538 |
| 同上，再續練 9 輪 | 574／136 |

- 靜止複製的圖會讓 seed 2 把靜止槳畫短，但不是唯一原因：E-23_auto_s2 原本就短 6.6%，沒放這批圖的 E-29_scratch_moving_s2 也短 9.8%。
- L027 要幾乎不漏，兩個 seed 都需要兩批圖一起放。
- 同一批圖從頭練沒有效果，原因不明。

## 限制
- E-29_finetune_short_s3 是從兩個 seed 裡挑出來的，數字偏樂觀。
- seed 之間的差距常比配方的差距大。

## 沒做完
兩組換起始權重的重做，用來驗證 E-29_finetune_short_s3 是不是運氣（當時代號 ca_s4、cb_s4）：
- E-29_finetune_short_from3_s4（cb_s4）：從 E-23_auto_s3 開始，換成訓練 seed 4。2026-12-31 在 `yolo_exp` 找到權重並補考：702 張失敗 19 張、大錯 4 張，L027 片頭漏 13 幀，和 E-29_finetune_short_s3（18、3、15）接近。所以同一個起點換訓練 seed 也做得到，不只是運氣；它的訓練清單沒有留下，「加全部短槳圖」是依 cb_s4 的用途推測。
- ca_s4：沒有找到權重，沒有成績。起點換成 seed 2 會不會好，還不知道。

## 指令
```
python tools/run.py val E-29            成績，和對照組比
python tools/run.py preview E-29        每組差在哪
python tools/run.py compare E-29_finetune_s2 E-29_finetune_short_s2      seed 2 壞在哪幾張圖
python tools/data.py recipe DS-short    新圖有哪些
```
當時的腳本在 `code/`，訓練與考試的輸出在 `log/`；只有加全部短槳圖那組留下訓練 log。
