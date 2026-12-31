---
title: 加入網路影片
date: 2026-12-14
status: 有效
decision: D-11
dataset: DS-v13
seeds: 2
alias: v12、v13
code: archive/report/v12/scripts/build_v12.py, archive/report/v12/scripts/build_v13.py, archive/report/v12/scripts/eval_v13.py
missing: 只留下 v1.2 的權重；其他權重與成績檔沒有搬到 Bongo 的筆電，可能還在 Bongo 的電腦，沒確認過
---
## 結論
沒看過的場景明顯變好：網路影片 3 在沒練過時總分 10.70 → 5.12、漏抓 5.2% → 0.1%，H01 2.27 → 1.82。再加 269 張後，T001、H01 沒有誤差 >5% 的畫面。

## 問題
訓練圖只有室內划船機。加入網路影片，沒看過的場景會不會變好？

## 做法
三組都從頭練 100 輪，設定相同，只差訓練圖：DS-v9 902 張、DS-v12 1,725 張、DS-v13 1,994 張。
每次訓練取最後 7 個存檔，兩個 seed 共 14 個，總分是其中最好／中位／最差：v9 1.58／1.68／2.00，v12 1.48／1.61／1.70，v13 1.42／1.55／1.68。

## 限制
- v13 練過網路影片 3 的 89 張，那組之後不能當泛化。
- v13 的 seed 4 是後來才補跑的，不在上面的總分裡。
- 成績是當時的舊腳本練的，`experiment.toml` 是 2026-12-31 照腳本改寫，沒有重練過。DS-v9、DS-v12 的暖身略有不同：當時固定 3 輪，現在照更新次數換算約 6.6 與 3.5 輪。

## 指令
```
python tools/run.py preview E-10        每組差在哪
python tools/data.py recipe DS-v13      用了哪些圖
```
