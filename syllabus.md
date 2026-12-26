# 課程大綱(Syllabus)

## 基本資訊

| 項目 | 內容 |
|---|---|
| 課程名稱 | 深度學習導論 |
| 課號 | CSIE3544AA |
| 學期 | 2026 秋季 |
| 學分 / 時數 | 3 學分 / 3 小時 |
| 上課時間地點 | 每週四下午,工A337 |
| 授課教師 | 江政欽 教授(ccchiang@gms.ndhu.edu.tw) |
| 助教 | 顏榮興、李哲瑋 |
| Office Hour | 週一 10:00–11:00(Mon. 10:00–11:00 AM) |

## 課程目標

培養學生深度學習技術的理論與實務應用能力,作為日後在機器學習與人工智慧領域研究與開發的專業基礎。

*To teach students the theory and practical application ability related to deep learning technologies as the professional foundation for their future research and development in machine learning and artificial intelligence.*

## 教科書與參考資料

- 主要教材:Ian Goodfellow, Yoshua Bengio, Aaron Courville, Deep Learning, MIT Press, 2016. ISBN: 978-0-262-03561-3
- 其他參考:見 [`references/`](references/)

## 評分方式

依教學計畫表(115 學年第 1 學期)登記的比例:

| 項目 | 比例 | 說明 |
|---|---|---|
| 平時成績(含出缺席與課堂參與) | 20% | |
| 期中考 | 25% | 第 9 週 |
| 期末考 | 15% | 第 17 週(12/31) |
| 期末專題 | 20% | 以影片與報告繳交 |
| 作業 | 20% | 3 次程式作業 |

總成績計算:

$$
S = 0.20\,S_{\text{part}} + 0.25\,S_{\text{mid}} + 0.15\,S_{\text{final}} + 0.20\,S_{\text{proj}} + 0.20\,S_{\text{hw}}
$$

教學計畫表登記的「期末考與專題」合計 35%,本課程分配為期末考 15%、期末專題 20%。

> 實際比例以第一週公告為準,任何異動記錄於 [`CHANGELOG.md`](CHANGELOG.md)。

### 作業

| 作業 | 主題 | 期間 |
|---|---|---|
| HW 01 | Backpropagation：以 NumPy 手寫兩層與三層 MLP、梯度檢查，完成非線性函數逼近及雙螺旋分類 | 2026-10-19 → 2026-11-16 23:59（台北時間） |
| HW 02（AA 班） | MLP vs. CNN 手勢影像辨識：用 PyTorch 比較兩種模型 | LabTube 預定 2026-12-10 08:00 開放，2026-12-31 23:59 截止（臺灣時間） |
| HW 03（期末專題） | [各組建立有使用者介面的深度學習展示系統](projects/README.md) | 2027-01-03 23:59 截止（台灣時間） |

HW 01 截止已於 2026-11-05 由 2026-11-09 23:59 延後一週至 2026-11-16 23:59。HW 02 細則見[AA 班 e 學苑公告](https://elearn4.ndhu.edu.tw/moodle/mod/forum/discuss.php?d=45069#p63234)，其他班級以各班 e 學苑公告為準。HW03 依 12/25–26 AA、AB 班期末專題公告辦理；此為繳交名稱與時程同步，不變更上方配分。

## 作業繳交規範

以下是一般程式作業的規定；HW03 期末專題另依 [專題繳交說明](projects/README.md) 和班級最新公告辦理。

1. 以個人作業 Repo 繳交(**私人 Repo,必須維持 Private**,邀請教師為協作者),截止前打標籤 `hwNN-submit`,**以 GitHub 紀錄的標籤推送時間為準**;流程見 [作業說明](assignments/README.md)
2. 遲交扣分:每遲交一天扣 10%,最多扣至 50%
3. 繳交內容須能在課程指定環境下重現
4. 成績與解答**不會**公開於本 Repo
5. 截止後有課堂**作業理解測驗**(題目取自學生自己的程式),用以校準作業分數,見 [作業說明](assignments/README.md)

## 期末專題（HW03）

- 各組建立具有使用者介面的深度學習展示系統；允許外部資料集與預訓練工具。
- 截止：2027-01-03 23:59（台灣時間）。
- 影片最長 10 分鐘，放在教師可觀看的平台；專題報告為 PDF，程式碼以 HW03 存於 GitHub。
- LabTube 提交專題名稱、全組姓名及學號、PDF、GitHub 與展示影片連結；線上展示連結選填。
- 個人作業 Repo 維持 Private；HW03 專題 Repo 可見度及是否需獨立 Repo 依教師確認，新公告未明訂。
- 第 17 週課堂只有 [期末考](exams/README.md)，不做現場專題發表。

細節及 AA、AB 班正式公告見 [期末專題繳交說明](projects/README.md)。

## 學術誠信

- 允許討論想法,但**程式碼與報告須獨立完成**
- 引用他人程式碼、模型或生成式 AI 輔助,須於作業中**明確標註來源與用途**
- 抄襲或代寫依校規處理

## 生成式 AI 使用政策

- 所有作業與期末專題**可以使用任何 AI 工具**。
- 唯一不可退讓的是:**你自己的思考必須在 Repo 裡看得見**。
- 每次有 AI 協助的 commit,訊息要依下列格式寫(以下為示範):

  ```
  fix: 修正輸出層反向傳播的符號錯誤
  AI-Tool: ChatGPT (GPT-4o)
  AI-Prompt: "我的梯度和數值梯度不一致,請檢查輸出層的反向傳播"
  AI-Reason: 數值梯度檢查沒通過,想找出錯誤位置
  Human-Judgment: 我自己重新推導了 dL/dz,確認 AI 指出的符號錯誤成立後才修改
  ```

- 請**多次小量提交**,不要在截止前一次大量 commit。
- AI agent 可以代為撰寫並推送 commit,但**必須先把完整訊息給你確認**。
- 教師可能隨機請你口頭說明任何一個 commit。
- 每份 `report.md` 末尾仍須有「AI 使用聲明與引用」(見 [作業說明](assignments/README.md))。

## 課堂規範

- 尊重他人,討論區禁止人身攻擊
- 請勿在公開 Issue / Discussion 張貼個資、學號、成績
