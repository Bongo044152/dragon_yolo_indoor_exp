# 總覽

由 `python tools/overview.py` 產生，不要手改。要改內容就改各筆紀錄，再重跑一次。

- 現用模型：[M-v1.5 短槳與回槳改善](models/M-v1.5%20短槳與回槳改善.md)
- 候選模型：無

## 待決定

- [D-25 舊實驗的缺口補哪些](decisions/D-25%20舊實驗的缺口補哪些.md)：建議只補 E-34 與 DS-hb2，其他不重練。每筆缺什麼，看總覽的「不完整的實驗與資料集」。

## 決策

### 模型

| 決策 | 狀態 | 原因 | 依據 | 其他 |
|---|---|---|---|---|
| [D-01 直接抓兩個端點，不用框加選線](decisions/D-01%20直接抓兩個端點，不用框加選線.md) | 採用 | 框加選線就算每幀都挑對線，中位誤差仍有 5.86%；總分 10.35，端點模型 1.64 | [E-01](experiments/E-01%20重現學長姊的方法（框＋選線）/README.md)、[E-02](experiments/E-02%20損失與增強組合（640）/README.md) | 沒測：他們原始的 5,400 張資料 |
| [D-02 損失用 σ 0.05、pose 1.2，加動態模糊](decisions/D-02%20損失用%20σ%200.05、pose%201.2，加動態模糊.md) | 採用 | 三者一起用在 T001 最穩；σ 0.05 三個 seed 都改善，pose 1.2 單獨用反而變差 | [E-02](experiments/E-02%20損失與增強組合（640）/README.md) | 沒測：三幀輸入下重測亮度與遮擋 |
| [D-03 輸入三幀灰階](decisions/D-03%20輸入三幀灰階.md) | 採用 | 總分中位 2.53 → 1.70，T001 漏抓 1.5% → 0；對調前後幀讓大錯誤由 12 次降到 2 次 | [E-04](experiments/E-04%20三幀輸入/README.md)、[E-05](experiments/E-05%20訓練時隨機對調前後幀/README.md) | 沒測：五幀以上、不等間隔的輸入 |
| [D-04 輸入解析度 960](decisions/D-04%20輸入解析度%20960.md) | 採用 | 總分中位 3.58 → 2.53，T001 漏抓 3.0% → 1.5% | [E-03](experiments/E-03%20輸入解析度%20640%20→%20960/README.md)、[E-07](experiments/E-07%20較快的模型（nano、640）/README.md) | 沒測：高於 960 的訓練 |
| [D-05 標註只用兩個端點，框外擴 15%](decisions/D-05%20標註只用兩個端點，框外擴%2015%25.md) | 採用 | 五點標註讓總分 2.53 → 3.80；外擴 30% 較差，5% 沒有比 15% 好 | [E-06](experiments/E-06%20五個關鍵點/README.md)、[E-08](experiments/E-08%20框外擴%205%25／30%25/README.md) | 沒測：外擴的第二個 seed（沒跑完） |
| [D-19 用點追蹤取代逐幀偵測](decisions/D-19%20用點追蹤取代逐幀偵測.md) | 不採用 | 槳尖 5～10 幀內就漂走，加上槳身擬合後 p95 仍有 69.8% | [E-09](experiments/E-09%20CoTracker3%20點追蹤/README.md) | 沒測：其他追蹤方法、和偵測混用 |

### 增強

| 決策 | 狀態 | 原因 | 依據 | 其他 |
|---|---|---|---|---|
| [D-06 間隔增強（拉大間隔、三幀相同）](decisions/D-06%20間隔增強（拉大間隔、三幀相同）.md) | 不採用 | 三幀相同能救靜止片頭，但兩種都讓快速回槳明顯變差（失敗約 7% → 18～52%） | [E-15](experiments/E-15%20間隔增強第一次（兩種混在一起）/README.md)、[E-16](experiments/E-16%20間隔增強接續練（分開測）/README.md)、[E-17](experiments/E-17%20間隔增強從頭練/README.md) | 沒測：三幀相同的低比例（DS-hb 裡約 3.6%，沒有單獨拆開測） |
| [D-07 畫上假的黑白物體或線條](decisions/D-07%20畫上假的黑白物體或線條.md) | 不採用 | 漏抓變少多半只是變成畫錯，兩個 seed 也不一致 | [E-18](experiments/E-18%20背景黑色物體增強/README.md)、[E-19](experiments/E-19%20幽靈線增強/README.md)、[E-20](experiments/E-20%20黑白物體增強（放輕劑量）/README.md) | 沒測：只用單一種效果；動態模糊加雜亂背景 |
| [D-08 抗晃動增強](decisions/D-08%20抗晃動增強.md) | 不採用 | 快速回槳失敗變成三到四倍；目前影片都用腳架，碰不到晃動問題 | [E-26](experiments/E-26%20弱點測試與抗晃動增強/README.md) | 沒測：真的很晃的影片（手上沒有）；單獨加暗處雜訊 |
| [D-09 換背景擴充場景](decisions/D-09%20換背景擴充場景.md) | 不採用 | 換背景只讓模型多錯 0.8～4.3 個百分點，沒到事先訂的 10，不值得花錢練 | [E-25](experiments/E-25%20換背景/README.md) | 沒測：真的拿換背景的圖去訓練 |
| [D-13 沿槳身壓短的增強](decisions/D-13%20沿槳身壓短的增強.md) | 證據不足 | v13 上三個 seed 的回槳都變好，但還沒在 DS-hb 上測過 | [E-27](experiments/E-27%20沿槳身壓短的增強/README.md) | 沒測：加在 DS-hb 上；L005 以外的快速回槳影片 |

### 資料

| 決策 | 狀態 | 原因 | 依據 | 其他 |
|---|---|---|---|---|
| [D-10 人工補靜止、短槳與片尾畫面](decisions/D-10%20人工補靜止、短槳與片尾畫面.md) | 不採用 | 136 張修好靜止片頭，卻讓回槳失敗多 11.5 個百分點；片尾 61 張單獨加看不出差別 | [E-11](experiments/E-11%20片尾%2061%20張/README.md)、[E-12](experiments/E-12%20加%20136%20張靜止與短槳/README.md)、[E-13](experiments/E-13%20拆開看：136%20張%20×%20片尾%2061%20張/README.md) | 沒測：在 DS-hb 上再加這些圖 |
| [D-11 優先增加場景種類，不要在同一部影片多塞圖](decisions/D-11%20優先增加場景種類，不要在同一部影片多塞圖.md) | 採用 | 同樣 600 張，六間房 4 組全贏兩間房；同一部影片多塞圖幾乎沒用 | [E-10](experiments/E-10%20加入網路影片/README.md)、[E-21](experiments/E-21%20每部影片設張數上限/README.md)、[E-22](experiments/E-22%20兩間房對六間房/README.md)、[E-24](experiments/E-24%20拿掉某類場景/README.md) | 沒測：單獨拿掉支架室內；全新的場地 |
| [D-12 用自動標註擴充訓練集](decisions/D-12%20用自動標註擴充訓練集.md) | 採用 | 考題失敗由 20 張降到 6／5 張，靜止片頭與快速回槳同時變好 | [E-23](experiments/E-23%20自動標註擴充/README.md) | 沒測：進步來自張數、影片數還是靜止畫面 |
| [D-14 用短槳新圖續練](decisions/D-14%20用短槳新圖續練.md) | 採用 | 補上「不動又短」的槳；再減少長槳不動的重複圖後，兩個 seed 都穩（失敗 6／8 張，前一版 20 張） | [E-28](experiments/E-28%20小資料微調/README.md)、[E-29](experiments/E-29%20加短槳新圖續練/README.md)、[E-34](experiments/E-34%20短槳續練時減少長槳不動的圖/README.md) | 沒測：第三個 seed 或交換起始權重；為什麼從頭練沒效果；L005 以外的快速回槳 |

### 後處理

| 決策 | 狀態 | 原因 | 依據 | 其他 |
|---|---|---|---|---|
| [D-15 平滑窗長依槳尖速度調整](decisions/D-15%20平滑窗長依槳尖速度調整.md) | 採用 | 固定 11 幀在快划時過度平滑，誤差 >4% 由 18 張變 170 張；依速度則維持 18 張 | [E-30](experiments/E-30%20平滑/README.md) | 沒測：門檻在其他影片上是否合適 |
| [D-16 補殘影缺口](decisions/D-16%20補殘影缺口.md) | 採用 | 不用重練就能補回大部分漏抓：17 段片段 v1.2.5 漏 2,738 → 197 幀 | [E-31](experiments/E-31%20補殘影缺口（撿回、補線、搬位置）/README.md)、[E-32](experiments/E-32%20曲線補缺口與「丟掉再補」/README.md) | 沒測：整支長影片；「丟掉再補」在 L005 以外的影片 |
| [D-18 後製慢放](decisions/D-18%20後製慢放.md) | 不採用 | 重複幀讓誤差變大，補幀和原始差不多 | [E-14](experiments/E-14%20後製慢放/README.md) | 沒測：高幀率拍攝 |

### 交付

| 決策 | 狀態 | 原因 | 依據 | 其他 |
|---|---|---|---|---|
| [D-17 骨架用現成模型，不和槳一起訓練](decisions/D-17%20骨架用現成模型，不和槳一起訓練.md) | 採用 | 現成模型的上半身已夠穩；一起訓練會讓槳變差 | [E-33](experiments/E-33%20骨架/README.md) | 沒測：角度的準確度（沒有人工量測） |
| [D-20 輕量版（yolo11n）](decisions/D-20%20輕量版（yolo11n）.md) | 擱置 | CPU 快約兩倍、準度略差，可行但不急 | [E-07](experiments/E-07%20較快的模型（nano、640）/README.md) | 沒測：用 DS-hb 重練 |
| [D-21 現用模型換成 v1.5](decisions/D-21%20現用模型換成%20v1.5.md) | 採用 | 考題失敗 20 → 6 張，9 支整片 91,112 幀只漏 3 幀 | [E-34](experiments/E-34%20短槳續練時減少長槳不動的圖/README.md) | 沒測：沒練過的新場地；快放 4 倍時槳尖會偏 |

### 規則

| 決策 | 狀態 | 原因 | 依據 | 其他 |
|---|---|---|---|---|
| [D-22 評估規則](decisions/D-22%20評估規則.md) | 採用 | 曾經只看漏抓、或只看總分就下錯結論 | Bongo 決定 |  |
| [D-23 哪些影片不進訓練](decisions/D-23%20哪些影片不進訓練.md) | 採用 | 考題進了訓練，分數就不能當真；教室等某些場景須留著當沒看過的場景 | Bongo 決定 |  |
| [D-24 專案範圍與優先順序](decisions/D-24%20專案範圍與優先順序.md) | 採用 | Bongo 決定先把殘影做好，其他再說 | Bongo 決定 |  |
| [D-25 舊實驗的缺口補哪些](decisions/D-25%20舊實驗的缺口補哪些.md) | 待決定 | 34 個實驗有 22 個只剩結論、數字和腳本，但多數已被後面的實驗取代；只有 E-34 和 DS-hb2 影響現用模型能不能重現 | 2026-12-31 盤點，Claude 的建議 |  |

## 模型演進

| 模型 | 狀態 | 前一版 | 改了什麼 | 資料集 | 依據 |
|---|---|---|---|---|---|
| [M-v0 學長姊的方法（重現）](models/M-v0%20學長姊的方法（重現）.md) | 舊版 | — | 起點：框模型加亮度選線 | [DS-v9](datasets/DS-v9%20第一版端點標註/README.md) | [E-01](experiments/E-01%20重現學長姊的方法（框＋選線）/README.md) |
| [M-v0.5 端點模型](models/M-v0.5%20端點模型.md) | 舊版 | [M-v0](models/M-v0%20學長姊的方法（重現）.md) | 改成直接抓兩個端點，新損失設定加動態模糊 | [DS-v9](datasets/DS-v9%20第一版端點標註/README.md) | [D-01](decisions/D-01%20直接抓兩個端點，不用框加選線.md)、[D-02](decisions/D-02%20損失用%20σ%200.05、pose%201.2，加動態模糊.md)、[E-02](experiments/E-02%20損失與增強組合（640）/README.md) |
| [M-v0.7 提高解析度](models/M-v0.7%20提高解析度.md) | 舊版 | [M-v0.5](models/M-v0.5%20端點模型.md) | 輸入 640 → 960 | [DS-v9](datasets/DS-v9%20第一版端點標註/README.md) | [D-04](decisions/D-04%20輸入解析度%20960.md)、[E-03](experiments/E-03%20輸入解析度%20640%20→%20960/README.md) |
| [M-v1 三幀輸入](models/M-v1%20三幀輸入.md) | 舊版 | [M-v0.7](models/M-v0.7%20提高解析度.md) | 輸入改三幀灰階，加平滑（v0.9 是沒有平滑的同一顆權重） | [DS-v9](datasets/DS-v9%20第一版端點標註/README.md) | [D-03](decisions/D-03%20輸入三幀灰階.md)、[E-04](experiments/E-04%20三幀輸入/README.md)、[E-05](experiments/E-05%20訓練時隨機對調前後幀/README.md) |
| [M-v1.2 加網路影片](models/M-v1.2%20加網路影片.md) | 舊版 | [M-v1](models/M-v1%20三幀輸入.md) | 訓練圖 902 → 1,994，加入網路影片 | [DS-v13](datasets/DS-v13%20人工標註的底子/README.md) | [D-11](decisions/D-11%20優先增加場景種類，不要在同一部影片多塞圖.md)、[E-10](experiments/E-10%20加入網路影片/README.md) |
| [M-v1lite 輕量版](models/M-v1lite%20輕量版.md) | 參考 | [M-v1](models/M-v1%20三幀輸入.md) | yolo11s 換成 yolo11n | [DS-v9](datasets/DS-v9%20第一版端點標註/README.md) | [E-07](experiments/E-07%20較快的模型（nano、640）/README.md) |
| [M-hb_s3 加自動標註](models/M-hb_s3%20加自動標註.md) | 參考 | [M-v1.2](models/M-v1.2%20加網路影片.md) | 加自動標註，30 支影片 | [DS-hb](datasets/DS-hb%20人工加自動標註/README.md) | [D-12](decisions/D-12%20用自動標註擴充訓練集.md)、[E-23](experiments/E-23%20自動標註擴充/README.md) |
| [M-v1.2.5 加靜止樣本](models/M-v1.2.5%20加靜止樣本.md) | 舊版 | [M-v1.2](models/M-v1.2%20加網路影片.md) | 加 136 張靜止與短槳 | [DS-v15](datasets/DS-v15%20加%20136%20張靜止與短槳/README.md) | [D-10](decisions/D-10%20人工補靜止、短槳與片尾畫面.md)、[E-12](experiments/E-12%20加%20136%20張靜止與短槳/README.md)、[E-13](experiments/E-13%20拆開看：136%20張%20×%20片尾%2061%20張/README.md) |
| [M-cs_s3 加短槳續練](models/M-cs_s3%20加短槳續練.md) | 參考 | [M-hb_s3](models/M-hb_s3%20加自動標註.md) | 用 DS-short 續練 9 輪 | [DS-hb](datasets/DS-hb%20人工加自動標註/README.md)、[DS-short](datasets/DS-short%20短槳新圖/README.md) | [D-14](decisions/D-14%20用短槳新圖續練.md)、[E-29](experiments/E-29%20加短槳新圖續練/README.md) |
| [M-lz_s4 展示用](models/M-lz_s4%20展示用.md) | 參考 | [M-hb_s3](models/M-hb_s3%20加自動標註.md) | 訓練圖加入考題影片、L 系列與壓短的圖 | [DS-gz2](datasets/DS-gz2%20含考題的大訓練集/README.md) | [E-23](experiments/E-23%20自動標註擴充/README.md)、[E-27](experiments/E-27%20沿槳身壓短的增強/README.md) |
| [M-v1.5 短槳與回槳改善](models/M-v1.5%20短槳與回槳改善.md) | 現用 | [M-hb_s3](models/M-hb_s3%20加自動標註.md) | 用 DS-hb2 續練 9 輪 | [DS-hb2](datasets/DS-hb2%20減少長槳不動的續練清單/README.md) | [D-14](decisions/D-14%20用短槳新圖續練.md)、[E-34](experiments/E-34%20短槳續練時減少長槳不動的圖/README.md) |
| [M-ng_s2 輕量版（含考題）](models/M-ng_s2%20輕量版（含考題）.md) | 參考 | [M-lz_s4](models/M-lz_s4%20展示用.md) | 換成 yolo11n | [DS-gz2](datasets/DS-gz2%20含考題的大訓練集/README.md) | [E-23](experiments/E-23%20自動標註擴充/README.md) |

## 資料集演進

| 資料集 | 狀態 | 張數 | 前一版 | 改了什麼 | 效果 | 依據 | 用它練的模型 |
|---|---|---|---|---|---|---|---|
| [DS-exam 考題](datasets/DS-exam%20考題/README.md) | 考題 | 702 張計分（檔案 706）；L027 片頭 1,202 幀 | — | 不是訓練資料，只用來考試 | — | — | — |
| [DS-short 短槳新圖](datasets/DS-short%20短槳新圖/README.md) | 使用中 | 不重複 874；訓練清單 950 | — | 不是新版，是搭配 DS-hb 的補充包：又短又不動、短而在動的槳 | L027 漏抓降到 1／15 幀，但兩個 seed 的考題失敗差很多（21 張對 3 張） | [E-29](experiments/E-29%20加短槳新圖續練/README.md) | [M-cs_s3](models/M-cs_s3%20加短槳續練.md) |
| [DS-v9 第一版端點標註](datasets/DS-v9%20第一版端點標註/README.md) | 舊版 | 902 | — | 起點：窗草地與支架室內的人工標註 | — | — | [M-v0](models/M-v0%20學長姊的方法（重現）.md)、[M-v0.5](models/M-v0.5%20端點模型.md)、[M-v0.7](models/M-v0.7%20提高解析度.md)、[M-v1](models/M-v1%20三幀輸入.md)、[M-v1lite](models/M-v1lite%20輕量版.md) |
| [DS-v12 加入網路影片](datasets/DS-v12%20加入網路影片/README.md) | 舊版 | 1,725 | [DS-v9](datasets/DS-v9%20第一版端點標註/README.md) | 加網路影片 1、2、5 共 823 張 | 沒練過的網路影片 3 總分 10.70 → 5.12，漏抓 5.2% → 0.1% | [E-10](experiments/E-10%20加入網路影片/README.md) | — |
| [DS-v13 人工標註的底子](datasets/DS-v13%20人工標註的底子/README.md) | 使用中 | 1,994 | [DS-v12](datasets/DS-v12%20加入網路影片/README.md) | 加網路影片 3～7 的新標註 269 張 | 總分中位 1.61 → 1.55，T001、H01 沒有誤差 >5% 的畫面 | [E-10](experiments/E-10%20加入網路影片/README.md) | [M-v1.2](models/M-v1.2%20加網路影片.md) |
| [DS-hb 人工加自動標註](datasets/DS-hb%20人工加自動標註/README.md) | 使用中 | 不重複 12,343（人工 1,994、自動 9,754、合成靜止 595）；訓練清單 16,331 | [DS-v13](datasets/DS-v13%20人工標註的底子/README.md) | 加自動標註 9,754 張、合成靜止 595 張；人工標註每張重複三次 | 靜止片頭與快速回槳同時變好，考題失敗降到 6／5 張 | [E-23](experiments/E-23%20自動標註擴充/README.md) | [M-hb_s3](models/M-hb_s3%20加自動標註.md)、[M-cs_s3](models/M-cs_s3%20加短槳續練.md) |
| [DS-v15 加 136 張靜止與短槳](datasets/DS-v15%20加%20136%20張靜止與短槳/README.md) | 舊版 | 2,130 | [DS-v13](datasets/DS-v13%20人工標註的底子/README.md) | 加 136 張靜止與短槳 | 開頭靜止的漏抓 14.8% → 0.2%，但快速回槳失敗多 11.5 個百分點 | [E-12](experiments/E-12%20加%20136%20張靜止與短槳/README.md)、[E-13](experiments/E-13%20拆開看：136%20張%20×%20片尾%2061%20張/README.md) | [M-v1.2.5](models/M-v1.2.5%20加靜止樣本.md) |
| [DS-gz2 含考題的大訓練集](datasets/DS-gz2%20含考題的大訓練集/README.md) | 舊版 | 32,739 | [DS-hb](datasets/DS-hb%20人工加自動標註/README.md) | 加考題影片、L 系列與壓短的圖 4,999 張 | 練過考題，分數不能和別人比 | — | [M-lz_s4](models/M-lz_s4%20展示用.md)、[M-ng_s2](models/M-ng_s2%20輕量版（含考題）.md) |
| [DS-hb2 減少長槳不動的續練清單](datasets/DS-hb2%20減少長槳不動的續練清單/README.md) | 使用中 | 訓練清單 15,422 | [DS-hb](datasets/DS-hb%20人工加自動標註/README.md) | 加 DS-short 的 950 張；長槳不動的重複圖由 1,938 張減到 79 張 | 兩個 seed 都穩，考題失敗 6／8 張（只加短槳圖是 3／21 張） | [E-34](experiments/E-34%20短槳續練時減少長槳不動的圖/README.md) | [M-v1.5](models/M-v1.5%20短槳與回槳改善.md) |

## 不完整的實驗與資料集

結論不明、沒做完，或缺權重、成績、清單的。缺什麼寫在各筆紀錄開頭的 `missing:`。

| 紀錄 | 狀態 | 缺什麼 |
|---|---|---|
| [E-01 重現學長姊的方法（框＋選線）](experiments/E-01%20重現學長姊的方法（框＋選線）/README.md) | 無效 | 權重與逐張成績沒有搬到 Bongo 的筆電，可能還在 Bongo 的電腦，沒確認過；data/ 只有各版本的彙總表 |
| [E-02 損失與增強組合（640）](experiments/E-02%20損失與增強組合（640）/README.md) | 有效 | 權重與成績檔沒有搬到 Bongo 的筆電，可能還在 Bongo 的電腦，沒確認過 |
| [E-03 輸入解析度 640 → 960](experiments/E-03%20輸入解析度%20640%20→%20960/README.md) | 有效 | 權重與成績檔沒有搬到 Bongo 的筆電，可能還在 Bongo 的電腦，沒確認過 |
| [E-04 三幀輸入](experiments/E-04%20三幀輸入/README.md) | 有效 | 權重與成績檔沒有搬到 Bongo 的筆電，可能還在 Bongo 的電腦，沒確認過 |
| [E-05 訓練時隨機對調前後幀](experiments/E-05%20訓練時隨機對調前後幀/README.md) | 有效 | 權重與成績檔沒有搬到 Bongo 的筆電，可能還在 Bongo 的電腦，沒確認過 |
| [E-06 五個關鍵點](experiments/E-06%20五個關鍵點/README.md) | 無效 | 權重與成績檔沒有搬到 Bongo 的筆電，可能還在 Bongo 的電腦，沒確認過 |
| [E-07 較快的模型（nano、640）](experiments/E-07%20較快的模型（nano、640）/README.md) | 有效 | 只留下 v1 與 v1lite 兩個權重；640 那組的權重與成績檔沒有搬到 Bongo 的筆電，可能還在 Bongo 的電腦，沒確認過 |
| [E-08 框外擴 5%／30%](experiments/E-08%20框外擴%205%25／30%25/README.md) | 沒做完 | 權重與成績檔沒有搬到 Bongo 的筆電，可能還在 Bongo 的電腦，沒確認過 |
| [E-09 CoTracker3 點追蹤](experiments/E-09%20CoTracker3%20點追蹤/README.md) | 無效 | 追蹤結果的座標檔沒有搬到 Bongo 的筆電，可能還在 Bongo 的電腦，沒確認過 |
| [E-10 加入網路影片](experiments/E-10%20加入網路影片/README.md) | 有效 | 只留下 v1.2 的權重；其他權重與成績檔沒有搬到 Bongo 的筆電，可能還在 Bongo 的電腦，沒確認過 |
| [E-11 片尾 61 張](experiments/E-11%20片尾%2061%20張/README.md) | 不明 | 權重與成績檔沒有搬到 Bongo 的筆電，可能還在 Bongo 的電腦，沒確認過 |
| [E-12 加 136 張靜止與短槳](experiments/E-12%20加%20136%20張靜止與短槳/README.md) | 有效 | 只留下 v1.2 與 v1.2.5 兩個權重，成績在 records/val；其他存檔沒有搬到 Bongo 的筆電，可能還在 Bongo 的電腦，沒確認過 |
| [E-13 拆開看：136 張 × 片尾 61 張](experiments/E-13%20拆開看：136%20張%20×%20片尾%2061%20張/README.md) | 有效 | 只留下 v1.2 與 v1.2.5 兩個權重，成績在 records/val；其他存檔沒有搬到 Bongo 的筆電，可能還在 Bongo 的電腦，沒確認過 |
| [E-15 間隔增強第一次（兩種混在一起）](experiments/E-15%20間隔增強第一次（兩種混在一起）/README.md) | 不明 | 權重與成績檔沒有搬到 Bongo 的筆電，可能還在 Bongo 的電腦，沒確認過 |
| [E-16 間隔增強接續練（分開測）](experiments/E-16%20間隔增強接續練（分開測）/README.md) | 無效 | 權重與成績檔沒有搬到 Bongo 的筆電，可能還在 Bongo 的電腦，沒確認過 |
| [E-17 間隔增強從頭練](experiments/E-17%20間隔增強從頭練/README.md) | 無效 | 權重與成績檔沒有搬到 Bongo 的筆電，可能還在 Bongo 的電腦，沒確認過 |
| [E-18 背景黑色物體增強](experiments/E-18%20背景黑色物體增強/README.md) | 無效 | 權重與成績檔沒有搬到 Bongo 的筆電，可能還在 Bongo 的電腦，沒確認過 |
| [E-19 幽靈線增強](experiments/E-19%20幽靈線增強/README.md) | 不明 | 權重與成績檔沒有搬到 Bongo 的筆電，可能還在 Bongo 的電腦，沒確認過 |
| [E-21 每部影片設張數上限](experiments/E-21%20每部影片設張數上限/README.md) | 有效 | 權重與成績檔沒有搬到 Bongo 的筆電，可能還在 Bongo 的電腦，沒確認過 |
| [E-22 兩間房對六間房](experiments/E-22%20兩間房對六間房/README.md) | 有效 | 8 組逐幀成績、權重、訓練設定。原本在 Bongo 電腦的 report/rooms/bk/，2026-12 搬到 Bongo 的筆電時漏掉，筆電和 Dragon Cloud 都找不到 |
| [E-23 自動標註擴充](experiments/E-23%20自動標註擴充/README.md) | 有效 | 只留下加自動標註的兩個權重，成績在 records/val；對照組的沒有帶過來 |
| [E-24 拿掉某類場景](experiments/E-24%20拿掉某類場景/README.md) | 有效 | 權重與成績檔沒有搬到 Bongo 的筆電，可能還在 Bongo 的電腦，沒確認過 |
| [E-25 換背景](experiments/E-25%20換背景/README.md) | 無效 | 合成的考題與逐張成績沒有搬到 Bongo 的筆電，可能還在 Bongo 的電腦，沒確認過 |
| [E-26 弱點測試與抗晃動增強](experiments/E-26%20弱點測試與抗晃動增強/README.md) | 無效 | 權重與成績檔沒有搬到 Bongo 的筆電，可能還在 Bongo 的電腦，沒確認過 |
| [E-27 沿槳身壓短的增強](experiments/E-27%20沿槳身壓短的增強/README.md) | 有效 | 權重與成績檔沒有搬到 Bongo 的筆電，可能還在 Bongo 的電腦，沒確認過 |
| [E-28 小資料微調](experiments/E-28%20小資料微調/README.md) | 無效 | 權重沒有帶過來；成績在 records/val，data/ 有 L027 與找原因的逐張座標 |
| [E-29 加短槳新圖續練](experiments/E-29%20加短槳新圖續練/README.md) | 不明 | — |
| [E-30 平滑](experiments/E-30%20平滑/README.md) | 有效 | data/ 是 524 張考題的預測與標註；影片的逐幀結果沒有留下 |
| [E-31 補殘影缺口（撿回、補線、搬位置）](experiments/E-31%20補殘影缺口（撿回、補線、搬位置）/README.md) | 有效 | 17 段片段的逐幀結果沒有留下，只有當時的腳本 |
| [E-32 曲線補缺口與「丟掉再補」](experiments/E-32%20曲線補缺口與「丟掉再補」/README.md) | 不明 | 33 份預測的逐幀結果沒有留下，只有當時的腳本 |
| [E-33 骨架](experiments/E-33%20骨架/README.md) | 有效 | 權重與成績檔沒有搬到 Bongo 的筆電，可能還在 Bongo 的電腦，沒確認過 |
| [E-34 短槳續練時減少長槳不動的圖](experiments/E-34%20短槳續練時減少長槳不動的圖/README.md) | 有效 | 訓練腳本、圖片清單與另一個 seed 的成績在 Bongo 的電腦，等 Bongo 拿過來 |
| [DS-v15 加 136 張靜止與短槳](datasets/DS-v15%20加%20136%20張靜止與短槳/README.md) | 舊版 | 加進來的 136 張圖沒有搬到 Bongo 的筆電，可能還在 Bongo 的電腦，沒確認過；沒有圖就無法重建清單 |
| [DS-gz2 含考題的大訓練集](datasets/DS-gz2%20含考題的大訓練集/README.md) | 舊版 | 加進來的圖沒有搬到 Bongo 的筆電，可能還在 Bongo 的電腦，沒確認過；沒有圖就無法重建清單 |
| [DS-hb2 減少長槳不動的續練清單](datasets/DS-hb2%20減少長槳不動的續練清單/README.md) | 使用中 | 清單與挑選規則在 Bongo 的電腦，等 Bongo 拿過來 |
