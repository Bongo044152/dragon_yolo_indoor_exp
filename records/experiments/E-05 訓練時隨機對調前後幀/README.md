---
title: 訓練時隨機對調前後幀
date: 2026-12-08
status: 有效
decision: D-03
dataset: DS-v9
seeds: 4
alias: E5、swap、bgr 0.5
code: archive/report/e4_e5/scripts/run_seeds.sh, archive/report/e4_e5/scripts/miss_all_ckpt.py
missing: 權重與成績檔沒有搬到 Bongo 的筆電，可能還在 Bongo 的電腦，沒確認過
---
## 結論
總分打平（中位都是 1.64），但大錯誤變少：誤差 >10% 由 12 次降到 2 次（各 11,956 次）。採用。

## 問題
三幀輸入會不會記住「動作一定往某個方向走」？訓練時隨機對調前後幀，能不能減少大錯誤？

## 做法
DS-v9 從頭練 100 輪，只差有沒有對調（機率 0.5），seed 1～4。每次訓練取最後 7 個存檔，全部一起算。

## 過關條件（事先訂的）
總分中位低於 1.70，而且兩個 seed 都改善。結果總分打平，是 Bongo 看到大錯誤變少後決定採用的。

## 限制
- 大錯誤全部集中在 C03 的第 3171～3174 幀，等於只看到一個地方變好。
- 成績是當時的舊腳本練的，`experiment.toml` 是 2026-12-31 照腳本改寫，沒有重練過。暖身長度略有不同：當時固定 3 輪，現在照更新次數換算約 6.6 輪。

## 指令
```
python tools/run.py preview E-05        每組差在哪
python tools/data.py recipe DS-v9       用了哪些圖
```
