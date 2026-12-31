# 龍舟船槳追蹤

從影片抓出船槳兩端（p1 握把端、p2 槳尖），畫成殘影影片，交給體育組看動作。

輸入是連續三幀的灰階畫面（前一幀、當前、後一幀），模型是 YOLO11s-pose。因為需要後一幀，只能離線跑。

## 從哪裡看起
- [records/overview.md](records/overview.md)：現用模型、所有決策、模型與資料集怎麼演進。先看這份。
- [records/experiments/](records/experiments/)：每個實驗的問題、做法、結論。格式最完整的是 E-20。
- [records/datasets/](records/datasets/)：每份資料集用了哪些影片、各幾張（`recipe.md`）。

## 第一次使用
1. 在 `config.toml` 填資料區和 Python 環境的位置。
2. 圖、影片、權重不在 git 裡，放在資料區（預設是隔壁的 `dragon_boat_data`）。
3. 需要 `ffmpeg`。帳密與 token 放 `.env`，寫法見 `tools/cloud.py`、`tools/data.py`。圖用 `python tools/data.py pull` 下載，權重用 `python tools/weights.py pull`。

## 做殘影影片
```
python tools/run.py video v1.5 影片.mp4                    一個模型，另附軌跡 csv
python tools/run.py video v1.2 v1.5 影片.mp4               兩個模型並排，--layout tb 改成上下
python tools/run.py video v1.5 影片.mp4 --smooth sg11 --fill curve
```
- `--smooth`：`speed` 依槳尖速度平滑（預設）、`sg11` 固定 11 幀、`none` 不平滑
- `--fill`：`auto` 撿回、補線、搬位置（預設）、`curve` 補線改用曲線、`none` 不補
- `--start 起始幀 --count 幀數`：只跑一段

影片存到資料區 `videos/`。裡面有選手的臉，不要公開。

## 看成績
所有模型都用同一批圖（`records/val/`）考，任何兩個模型都能比。
```
python tools/run.py val                                    完整大表
python tools/run.py val E-20                               一個實驗，和它的對照組比
python tools/run.py val 模型 模型 --baseline v1.5           自己挑模型比
python tools/run.py compare 模型                            它失敗的是哪幾張圖
python tools/run.py compare 模型A 模型B                     B 在哪幾張圖變好、變壞
```
結果寫到 `tmp/`，終端只印路徑。失敗的定義見 D-22。

## 做一個新實驗
1. 複製 `records/template-experiment.md`，先寫問題、做法、過關條件。
2. 寫 `experiment.toml`：有哪幾組、用什麼資料、什麼增強。照 E-20 改最快。
3. 預覽、訓練、看成績：
```
python tools/run.py preview E-xx                           每組差在哪、增強長什麼樣
python tools/run.py train E-xx --dry                       只印每組幾張、幾輪
python tools/run.py train E-xx                             練好的權重自動命名
python tools/run.py val E-xx                               沒考過的模型會先考
```
4. 把結論寫回 README，更新對應的決策，跑 `python tools/overview.py`。

## 其他
```
python tools/status.py                                     現在在跑什麼、GPU 與磁碟
python tools/check.py                                      commit 前的檢查
python tools/data.py recipe DS-xx                          由配方產生資料集清單
```
資料夾用途與寫紀錄的規則在 [CLAUDE.md](CLAUDE.md)，人和 AI 都照這份。
