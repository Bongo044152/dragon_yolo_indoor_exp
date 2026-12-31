---
language: zh
library_name: ultralytics
pipeline_tag: keypoint-detection
base_model: Ultralytics/YOLO11
tags:
- pose-estimation
- yolo11
- dragon-boat
---
# 龍舟船槳端點模型

從划船機側面影片抓出船槳的兩個端點，用來畫殘影影片。一次只抓一支槳。

**要用就選 `v1.5.pt`。** 其他是舊版本與實驗留下來比較用的。

## 輸入與輸出
| | |
|---|---|
| 架構 | YOLO11s-pose（`v1lite`、`E-23_demo_nano_s2` 是 YOLO11n-pose） |
| 輸入（正式版本 v1 之後） | **三幀灰階**：前一幀、當前、後一幀疊成三個通道，`imgsz=960` |
| 輸出 | 一個框與兩個點：第 0 點 p1 是握把端，第 1 點 p2 是槳尖 |
| 信心門檻 | 0.25 |

不能直接餵彩色圖。需要後一幀，所以只能離線跑，不能即時。

## 使用
```python
import cv2
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

# 私有 repo，先登入：hf auth login
model = YOLO(hf_hub_download("{{repo}}", "v1.5.pt"))

video, gray = cv2.VideoCapture("video.mp4"), []
while True:
    ok, frame = video.read()          # 照順序讀，不要跳時間：影片的影格率不固定
    if not ok:
        break
    gray.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    if len(gray) < 3:
        continue
    r = model(cv2.merge(gray), imgsz=960, conf=0.25, max_det=1, verbose=False)[0]
    if len(r.boxes):
        p1, p2 = r.keypoints.xy[0].tolist()   # 中間那一幀的握把端、槳尖，單位是像素
        print(p1, p2)
    gray.pop(0)
```
這段只有模型的原始輸出，影片的第一幀和最後一幀會略過。補漏抓、平滑和畫殘影在專案的 `src/infer.py`。

## 成績
考題是 {{count}} 張人工標註的圖（val 第 {{version}} 版），除了標「練過 val」的模型，這些圖都沒進過訓練。誤差是兩端點取大，除以槳長。所有數字越低越好。

- **失敗**：漏抓、誤差 >10%、超出標註容忍範圍、角度差 >3°，中一項就算
- **嚴重**：連續 5 幀裡有 3 張以上失敗，會讓殘影明顯壞掉

### 正式版本
{{versions}}
### 實驗
檔名是「實驗編號\_組名\_s種子」。同一組的不同種子差距常比配方的差距還大，不要只看一個種子下結論。

檔名最後的 `e98` 是第 98 輪的存檔，沒寫就是採用的那一輪。`E-28_b_mix30` 這類是兩個模型的權重平均。

{{experiments}}
### 沒有考過的
早期的模型與同一次訓練的其他存檔，留著核對舊實驗用。**輸入是彩色的不能照上面的範例跑**，要餵單幀彩色圖。

{{others}}
## 限制
- **數字偏樂觀**：v1.2.5 與 v1.5 是看過考題後才挑出來的。
- **「練過 val」的兩個模型**，訓練圖含考題的影片，成績不能和別人比。
- 考題裡的「網路影片 3」有 109 張，v1.2 之後的版本練過同一支影片的其他 89 張，這組不算沒看過的場景。C03、B18 也有同一支影片的其他片段在訓練集。
- 快速回槳最難：槳移動太快、在畫面上變得很短時，槳尖可能偏掉。考題只有一支影片涵蓋這個動作。
- 只在腳架拍的側面影片驗證過，畫面晃動時沒有把握。
- 負樣本沒有量過，沒有槳的畫面可能會誤報。

## 訓練資料
划船機側面影片，分三類場地：支架室內、窗草地、網路影片。教室刻意不進訓練，留作沒看過的場景。
圖與標註在私有的 [{{dataset}}](https://huggingface.co/datasets/{{dataset}})，裡面有選手的臉，不公開。

## 授權
由 Ultralytics YOLO11 的預訓練權重練成，Ultralytics 以 AGPL-3.0 授權。
