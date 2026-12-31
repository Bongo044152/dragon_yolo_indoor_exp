---
title: 短槳與回槳改善
status: 現用
dataset: DS-hb2
parent: M-hb_s3
change: 用 DS-hb2 續練 9 輪
weights: weights/v1.5.pt
evidence: D-14, E-34
missing: 重練的方法
---
## 結論
2026-12-25 起的現用版本，取代 M-v1.2.5。考題失敗 20 → 6 張，L027 片頭漏抓 615 → 0 幀，快速回槳、短槳、開頭靜止都變好。架構與輸入不變，權重可直接替換。

## 位置
舊代號 nz_s3。示範影片與說明在 Dragon Cloud 的 /bongo/models/yolo11s-pose_v1.5/。權重檔取自 Bongo 筆電上的舊專案資料夾，重考結果與說明一致。

## 限制
前一版寫 M-hb_s3 是依「seed 3、從頭練 44 輪」推得，說明文件沒有寫明是哪個檔案。

## 缺什麼
- 原因：權重可以直接用，但訓練清單與腳本不在 repo，所以不能重練。
- 怎麼補：先補 DS-hb2 與 E-34。
