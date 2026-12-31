---
title: 拿掉某類場景
date: 2026-12-24
status: 有效
decision: D-11
dataset: DS-hb
seeds: 2
alias: xnet、xgrs、c03test
code: archive/analysis/auto/ablate.py, archive/analysis/train_rooms/make_noc03.py, archive/analysis/train_rooms/score_noc03.py
missing: 權重與成績檔沒有搬到 Bongo 的筆電，可能還在 Bongo 的電腦，沒確認過
---
## 結論
拿掉窗草地（24% 的圖）連室內考題都垮：總分 1.40 → 2.00，回槳失敗 3.4% → 34.2%。拿掉網路影片（42%）只讓回槳變差到 9.2／7.9%。

## 問題
哪一類場景真的有用？把它整類拿掉，看會壞在哪。

## 做法
從 DS-hb 拿掉網路影片或窗草地，更新次數不變，和 E-23 加自動標註那組比。
另外驗證 C03（60 張短槳）：放進兩間房的模型，回槳失敗由 44% 降到 6%；但從完整資料拿掉它只小幅變差。

## 過關條件
沒有找到事先寫死的條件。

## 限制
- 窗草地與 C03 都只有一個 seed。支架室內沒有單獨拿掉過。
- C03 那組用到考題的圖，而且是照特製清單換圖，沒有寫進 `experiment.toml`。當時的腳本是 `archive/analysis/train_rooms/make_noc03.py`。
- 成績是當時的舊腳本練的，`experiment.toml` 是 2026-12-31 照腳本改寫，沒有重練過。

## 指令
```
python tools/run.py preview E-24        每組差在哪
python tools/data.py recipe DS-hb       用了哪些圖
```
