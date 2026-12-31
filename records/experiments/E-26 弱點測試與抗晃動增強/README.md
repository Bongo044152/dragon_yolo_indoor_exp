---
title: 弱點測試與抗晃動增強
date: 2026-12-24
status: 無效
decision: D-08
dataset: DS-v13
seeds: 3
alias: weak、shake、ks、vk、vkz
code: archive/analysis/weak/perturb.py, archive/analysis/shake/aug_shake.py, archive/analysis/shake/score12.py
missing: 權重與成績檔沒有搬到 Bongo 的筆電，可能還在 Bongo 的電腦，沒確認過
---
## 結論
抗晃動增強讓靜止變好、快速回槳變差三到四倍（7.2／7.4／7.3% → 22.8／29.0／31.6%），三個 seed 一致。目前的影片都用腳架，晃動在 0.1 像素以下，碰不到這個問題。

## 問題
模型怕什麼樣的畫面？找到弱點後，用增強能不能補起來？

## 做法
先把 60 張教室圖用電腦弄壞來測。怕的是：前後幀晃 2 像素以上、三幀完全相同、暗加雜訊。旋轉、斜拍、遠近、過曝、失焦、壓縮都不怕。
再加增強從頭練：40% 的圖讓前後幀平移 0.3～12 像素，20% 的圖加雜訊、其中一半先變暗。和 v1.2 的配方比，seed 2、3、4。

## 過關條件（事先訂的）
從頭練這組：五組考題的平均要變好，照算是「過」，但那是靜止變好、回槳變差互相抵銷，所以不採用。
從展示用模型續練那組：片段漏抓最多 20 幀、L005 回槳失敗最多 3%。結果漏抓 37／45 幀、回槳 2.5／4.9%，不過。

## 限制
- 晃動與雜訊是一起加的，分不出是哪個害回槳變差。
- 續練那組，以及和「壓短槳身」一起加的那組，圖的清單沒有帶過來，不在 `experiment.toml` 裡。
- 成績是當時的舊腳本練的，`experiment.toml` 是 2026-12-31 照腳本改寫，沒有重練過。

## 指令
```
python tools/run.py preview E-26        每組差在哪
python tools/data.py recipe DS-v13       用了哪些圖
```
