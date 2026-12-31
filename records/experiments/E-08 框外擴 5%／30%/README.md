---
title: 框外擴 5%／30%
date: 2026-12-23
status: 沒做完
decision: D-05
dataset: DS-v13
seeds: 1
alias: margin、m05、m30
code: archive/report/margin/make_margin.py, archive/analysis/train_static/cmp_margin.py
missing: 權重與成績檔沒有搬到 Bongo 的筆電，可能還在 Bongo 的電腦，沒確認過
---
## 結論
30% 較差，5% 沒有比 15% 好，維持 15%。只有 seed 3 有完整成績。

## 問題
偵測框是由兩端點往外擴出來的，擴多少從來沒比較過。現用的 15% 合適嗎？

## 做法
其他設定不變，用外擴 5%、30% 各重訓一次，和 15% 比。

## 過關條件
沒有留下事先訂的條件。

## 結果
誤差 >4%：5% 2.5%、15% 2.7%、30% 3.6%；T001：1.3%、0、2.7%。seed 2 的 30% 停在第 54 輪，5% 沒評估。

## 限制
- 只有 seed 3。30% 每一欄都較差，方向可信；5% 和 15% 的差距在波動範圍內。
- seed 2 沒跑完，不補跑。出現「框太小抓不到」或「框太大抓到別的東西」的失敗時再重開。

## 指令
```
python tools/data.py recipe DS-v13      用了哪些圖
```
