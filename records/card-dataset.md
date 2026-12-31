---
language: zh
pretty_name: 龍舟船槳端點
task_categories:
- keypoint-detection
tags:
- pose-estimation
- dragon-boat
viewer: false
---
# 龍舟船槳端點資料集

划船機側面影片的畫面，標出船槳的兩個端點，用來訓練 [{{weights}}](https://huggingface.co/{{weights}})。

**圖裡有選手的臉。repo 必須保持私有，不要公開、不要轉傳。**

## 圖包
一個圖包是一個 zip，目前版本 `{{version}}`，共 {{total}} 個檔案。

{{packs}}
human、auto、still 合起來就是主要的訓練集；short 是後來補「槳在畫面上很短」的圖；exam 只用來考試，**不要拿去訓練**。

圖包做好就不改，要加圖就做新的一包。每次訓練用哪些圖、各重複幾次，寫在專案的 `records/datasets/`，不是整包直接拿去練。

## 場地
訓練圖的張數：

{{scenes}}
教室刻意不進訓練，留作沒看過的場景。

## 圖的格式
每張圖是**三幀灰階**疊成的彩色圖，看起來會有彩色殘影，這是正常的。用 OpenCV 讀進來是 B＝前一幀、G＝當前、R＝後一幀，標註屬於中間那幀。

- 都是 960×540。訓練圖是 JPEG，考題是 WebP
- 檔名是「種類\_影片\_幀號」，影片只用代號，例如 `h_A01_000035_0.jpg`。幀號是解碼順序

| 開頭 | 圖包 | 意思 |
|---|---|---|
| `h` | human | 人工標註 |
| `a` | auto | 自動標註 |
| `s` | still | 合成靜止：同一幀疊三次再加雜訊 |
| `m`、`s` | short | 自動標註：在動、做成靜止 |
| `r`、`k` | short | 人工標註：在動、做成靜止 |

## 標註
每張圖一支槳、兩個點：p1 是握把端，p2 是槳尖。座標都除以圖的寬高，介於 0～1。

- **訓練圖的標註不在 zip 裡**，在專案的 `records/datasets/packs/<圖包>.csv`，欄位是框的中心與寬高（`cx cy w h`）、兩點座標與可見度（`p1x p1y p1v p2x p2y p2v`）。框是兩端點的外接框再往外擴 15% 槳長
- **考題的標註**在 `exam.zip` 的 `exam/labels.csv`，`x1 y1` 是 p1、`x2 y2` 是 p2
- `exam/L027.mp4` 是一支沒有標註的影片片段，用來數漏抓

## 下載
在專案裡，會核對雜湊、解壓到資料區，並產生 YOLO 標註檔：
```
python tools/data.py pull              全部
python tools/data.py pull human exam   只要幾包
```
不用專案，只拿圖：
```python
import zipfile
from huggingface_hub import hf_hub_download

# 私有 repo，先登入：hf auth login
f = hf_hub_download("{{repo}}", "still.zip", repo_type="dataset", revision="{{version}}")
zipfile.ZipFile(f).extractall("data")
```

## 已知問題
- 握把端的點法不完全一致：有的點在握把末端，有的點在手上。
- 自動標註由多個模型合議產生。從當時全部 19,492 張（這個 repo 收了其中一部分）人工抽看隨機 200 張，錯 2 張；另外挑最可疑的 120 張，錯 10 張，多半是快速回槳時槳尖糊掉。
- 考題的 T001 與 H01 是同一間房；快速回槳只有一支影片、一位選手。
- 考題的「網路影片 3」和訓練圖有同一支影片的不同畫面，C03、B18 也是。
