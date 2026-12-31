# 龍舟船槳追蹤

從影片抓出船槳兩端（p1 握把端、p2 槳尖），畫成殘影影片，交給體育組看動作。

輸入是連續三幀的灰階畫面（前一幀、當前、後一幀），模型是 YOLO11s-pose。因為需要後一幀，只能離線跑。

## 從哪裡看起
- [records/overview.md](records/overview.md)：現用模型、所有決策、模型與資料集怎麼演進。先看這份。
- [records/experiments/](records/experiments/)：每個實驗的問題、做法、結論。格式最完整的是 E-20。
- [records/datasets/](records/datasets/)：每份資料集用了哪些影片、各幾張（`recipe.md`）。

## 第一次使用
1. 裝 `ffmpeg` 和 Python 3.11 以上。照 [pytorch.org](https://pytorch.org) 裝有 CUDA 的 torch，再跑 `pip install -r requirements.txt`。
2. 啟用 hook。沒做這步，commit 與 push 都不會檢查：
```
git config core.hooksPath .githooks
```
3. 在根目錄新增 `config.local.toml`，寫自己電腦的位置：
```toml
data = "../dragon_boat_data"      # 資料區：圖、影片、權重放這裡，不在 git 裡
python = "C:/.../python.exe"      # 裝了 torch 的 Python
hf_owner = "..."                 # Hugging Face 帳號名，向 Bongo 拿。不要寫進會進 git 的檔案
```
4. 請 Bongo 開 Hugging Face 兩個私有 repo 的權限，用自己的帳號產生 token，在根目錄新增 `.env`：
```
HF_TOKEN=...
DRAGON_USER=...
DRAGON_PASSWORD=...
```
後兩行是 Dragon Cloud（組內私有雲端硬碟）的帳密，不用它就不必填。
5. 下載圖與權重，再檢查：
```
python tools/data.py pull
python tools/weights.py pull v1.5
python tools/status.py
```

## 用 AI 開發
這個專案大多由 AI 寫程式和紀錄，人負責決定。規則都在 [CLAUDE.md](CLAUDE.md)，Claude Code 會自動讀；用別的工具就先叫它讀這份。

在專案資料夾開 AI，直接講要做什麼，例如：
- 「讀總覽，告訴我現在用哪個模型、還有什麼沒解決」
- 「用 v1.5 幫這支影片做殘影」
- 「我想試某某增強，照 E-20 開一個新實驗，先寫問題和過關條件給我看」
- 「比較 v1.5 和 E-29_finetune_short_s3，錯在哪幾張」

人要做的事：
- **看圖再決定。** AI 說變好了，就叫它跑 `compare`，自己看錯在哪。
- **過關條件先定。** 看成績前寫死，不要看完再改。
- **結論要進紀錄。** 對話會消失，下一個人和下一個 AI 只看得到 `records/`。
- 花錢（租 GPU）、刪檔、commit、push，AI 會先問。

hook 會自動擋下這些：

| 時機 | 擋什麼 |
|---|---|
| commit | 金鑰、密碼、姓名、信箱、照片、影片、權重 |
| commit | 引用的結論改過但沒重新確認、改動舊的 val 資料、總覽沒更新、看不出是哪台電腦的寫法 |
| commit | 不能重現卻沒寫「缺什麼」、程式寫死某台電腦的路徑 |
| push | 遠端還沒有的整段歷史再掃一次，後來刪掉的檔案也算 |

被擋時不要用 `--no-verify` 跳過，把訊息貼給 AI 處理。選手姓名可以寫在根目錄的 `names.txt`（一行一個，不進 git），hook 就會多擋這些名字；沒有這個檔，只擋得到檔名含中文的影片與照片。

## 名詞
| 名詞 | 意思 |
|---|---|
| Bongo | 專案負責人。紀錄裡的決定，沒特別寫就是 Bongo 做的 |
| Bongo 的電腦 | 2026-12 底以前做實驗的 Linux 電腦。有些原始影片、舊權重與成績還在裡面，沒拿出來 |
| Bongo 的筆電 | 2026-12-30 起整理這個 repo 的 Windows 筆電 |
| `yolo_exp` | Bongo 筆電上的舊工作區。權重已上傳 Hugging Face，圖與影片沒有。紀錄寫到它，就是要請 Bongo 拿 |
| 租用機 | Bongo 自己租來做實驗的 GPU 主機，`tools/pod.py` 是給這種用法的。其他人不一定需要 |
| missing、缺什麼 | 照現在的 repo 跑不起來、看不懂或無法重現。每筆都寫了原因和怎麼補 |
| 資料區 | 放圖、影片、權重的資料夾，不進 git |
| Dragon Cloud | 組內私有雲端硬碟 |
| 學長姊的方法 | 這個專案之前的做法：先框出槳，再用亮度選線（E-01） |
| 考題、val | 固定拿來評分的 702 張圖，不進訓練 |
| 回槳 | 槳出水後往前擺的動作，速度最快、最容易抓錯 |
| 續練 | 拿練好的權重接著練幾輪，不是從頭練 |
| seed | 訓練的亂數種子。同樣配方換 seed 成績會不同，所以至少跑兩個 |
| T001、L005、B06 | 影片代號，用來取代含姓名的原檔名 |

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
在哪裡訓練由你決定：自己的電腦、Colab、租 GPU 都可以，只要照 `experiment.toml` 跑、把成績收回 `records/`。
- 顯存 8 GB 加 `--batch 8`。
- 用 ssh 連得到的主機可以用 `tools/pod.py` 上傳、執行、抓結果。
- Colab 的步驟還沒驗證過。用 Colab 的人請把可行的步驟補在這裡。

4. 把結論寫回 README，更新對應的決策，跑 `python tools/overview.py`。

## 跑法特殊的實驗
套不進 `experiment.toml` 的實驗（例如不訓練），獨立處理，不走 `train`、`preview`、`val`。在實驗的 README 開頭加一行：
```
special: 怎麼特殊，一句話
```
腳本放它的 `code/`，重現用的完整指令寫在「## 指令」。用現有的任務指令執行，`status.py` 看得到：
```
python tools/run.py --exp E-35 render -- python "records/experiments/E-35 標題/code/render.py"
```
腳本可以 `import utils`。要用 GPU 加 `--gpu`。

## 其他
```
python tools/status.py                                     現在在跑什麼、GPU 與磁碟
python tools/check.py                                      檢查紀錄（commit 時會自動跑）
python tools/scan.py                                       掃整個歷史有沒有金鑰、姓名（commit、push 時會自動跑）
python tools/data.py recipe DS-xx                          由配方產生資料集清單
```
寫紀錄的規則在 [CLAUDE.md](CLAUDE.md)，人和 AI 都照這份。
