# HW 02 — MLP vs. CNN：手勢影像辨識效果比較 Hand Gesture Recognition

| 項目 | 內容 |
|---|---|
| 發佈日 | 2026-12-10 |
| 截止日 | 2026-12-31（23:59，台北時間） |
| 繳交方式 | 個人 Private Repo `idl-2026-hw-<學號>` 的 `hw02/`，邀請 `ndhuccc` 為協作者，截止前推送 `hw02-submit` 標籤；詳見 [作業總說明](../README.md)，並於 LabTube 登記作業目錄、上傳結果圖 |
| 配分 | 100 |
| 對應單元 | 卷積神經網路 Convolutional Neural Networks |
| 預計花費 | 約 10–14 小時 |

## 課程競賽與 Kaggle 連結 Class Competition

- 課程競賽 Class competition：Kaggle「IDL115 Hand Gesture Recognition 2026」（本課程專用、需用邀請連結加入），24 類手勢、$28\times28$ 灰階影像，以準確率 (accuracy) 評分，截止 2026-12-31 23:59（台北時間）
- **⚠️ 隊名必須是學號 Your Team Name MUST be your student ID**：加入競賽後、第一次提交前，到 Team 分頁 [https://www.kaggle.com/competitions/idl115-hgr-2026/team](https://www.kaggle.com/competitions/idl115-hgr-2026/team) 把 Team Name 改成你的學號（例如 `410xxxxxx`）。**Leaderboard 上看不到學號的提交一律不予計分。** 每人一隊，不可組隊；每天最多提交 5 次。
- **Kaggle 連結 Links**（可直接複製網址 copy the URLs）：
  - 加入競賽 Join：邀請連結不公開，請見 LabTube 作業說明或課堂／e 學苑公告 (the invitation link is not published here; see the LabTube assignment page or the class announcement)
  - 競賽首頁 Competition：[https://www.kaggle.com/competitions/idl115-hgr-2026](https://www.kaggle.com/competitions/idl115-hgr-2026)
  - 隊名設定 Team：[https://www.kaggle.com/competitions/idl115-hgr-2026/team](https://www.kaggle.com/competitions/idl115-hgr-2026/team)
  - 資料下載 Data：[https://www.kaggle.com/competitions/idl115-hgr-2026/data](https://www.kaggle.com/competitions/idl115-hgr-2026/data)
  - 排行榜 Leaderboard：[https://www.kaggle.com/competitions/idl115-hgr-2026/leaderboard](https://www.kaggle.com/competitions/idl115-hgr-2026/leaderboard)
  - 我的提交 Submissions：[https://www.kaggle.com/competitions/idl115-hgr-2026/submissions](https://www.kaggle.com/competitions/idl115-hgr-2026/submissions)
  - 2019 年舊版競賽（僅供比較）2019 edition：[https://www.kaggle.com/competitions/hgr/leaderboard](https://www.kaggle.com/competitions/hgr/leaderboard)

## 學習目標 Learning Objectives

完成後你能 After this assignment you will be able to：

1. 說明「把影像攤平後餵給 MLP」與「卷積神經網路 CNN」在連接方式、參數數量與歸納偏置 (inductive bias) 上的差異。*Explain how a flattened-input MLP and a CNN differ in connectivity, parameter count and inductive bias*（對應 [CNN vs. Flatten MLP](../../lectures/lec06-kp01-cnn-vs-flatten-mlp.md) 與 [稀疏連接與參數共享](../../lectures/lec06-kp04-sparse-connectivity-parameter-sharing.md)）。
2. 正確計算卷積層與池化層的輸出尺寸 (output size) 和參數個數。*Compute output shapes and parameter counts of conv and pooling layers*（對應 [Stride、通道、Padding 與輸出尺寸](../../lectures/lec06-kp06-stride-channels-padding-output-size.md)）。
3. 在同一份手勢影像資料、相同的分割與訓練預算下，訓練 MLP 與 CNN 並以多項指標做公平比較 (fair comparison)。*Train both models under the same split and budget and compare them fairly*（對應 [資料分割](../../lectures/lec04-kp01-data-splits-and-cheating.md)）。
4. 以平移測試驗證 CNN 的平移等變性 (translation equivariance)／池化不變性 (invariance)，並以證據解釋兩種模型的表現差異。*Use shift tests to explain, with evidence, why the two models behave differently*（對應 [平移等變性](../../lectures/lec06-kp05-translation-equivariance.md) 與 [池化與不變性](../../lectures/lec06-kp08-pooling-invariance-downsampling.md)）。

## 背景與先備知識 Background

手勢辨識是典型的影像分類問題：輸入一張手部影像，輸出它屬於哪一種手勢。

**MLP 的做法**是把 $H\times W\times C$ 的影像攤平成長度 $HWC$ 的向量，每個隱藏單元都連到所有像素（全連接 fully connected）；同一個手勢只要在畫面中移動幾個像素，輸入向量就完全不同。**CNN 的做法**是用小卷積核在影像上滑動，同一組權重在每個位置共用（參數共享 parameter sharing），每個輸出只看局部區域（稀疏連接 sparse connectivity），再以池化 (pooling) 降低解析度。

卷積層輸出尺寸 Conv output size（每個空間維度）：

$$
O=\left\lfloor\frac{I+2P-K}{S}\right\rfloor+1
$$

其中 $I$ 為輸入尺寸、$K$ 為卷積核大小、$P$ 為 padding、$S$ 為 stride。一層 $C_{in}\to C_{out}$、核大小 $K\times K$ 的卷積層參數個數為 $C_{out}(K^2C_{in}+1)$；一層 $n_{in}\to n_{out}$ 的全連接層為 $n_{out}(n_{in}+1)$。

多類別分類使用 softmax 輸出與交叉熵 (cross-entropy) $L_{\mathrm{CE}}=-\frac{1}{m}\sum_{i=1}^m\log\hat p_{i,y_i}$。

先備知識 Prerequisites：HW01 的 MLP 與反向傳播、mini-batch 訓練、訓練／驗證／測試集的用途、卷積與池化（第 6 講）。

## 題目 Tasks

> **不按題目分配個別分數 (no per-task points)。** 第 1 題主要對應「推導正確性」；第 2–5 題對應「實驗與圖表」；程式、設定、執行說明、提交紀錄與 AI commit 四欄對應「重現性」。統一依下方 Rubric 評分。

### 第 1 題：架構設計、輸出尺寸與參數計算 Task 1: Architecture, Output Shapes & Parameter Counts（`report.md` §2）

*Design an MLP and a CNN for 28×28 grayscale input, and tabulate every layer's output shape and parameter count with the formulas used.*


- **任務 Task**：設計一個 MLP 與一個 CNN，輸入都是 Kaggle 提供的 $28\times28$ 灰階影像（MLP 吃攤平後的 784 維向量，CNN 吃 $1\times28\times28$ 張量）。逐層列出兩個模型的張量形狀與參數個數，並寫出計算過程。
- **架構要求 Architecture**：
  - **MLP**：攤平輸入後至少 2 個隱藏層（例如 `784–512–128–24`），隱藏層使用 ReLU。
  - **CNN**：至少 2 個「卷積 + ReLU + 池化」區塊，後接全連接分類層（LeNet 式骨架即可，參考 [LeNet](../../lectures/lec06-kp10-lenet-cnn-skeleton.md)）。
  - 輸出層為 24 類 softmax。注意：類別編號是 0–24 但**沒有 9**（共 24 類，編號不連續），請先把標籤重新對應到 0–23 再訓練，預測時再對應回原編號，並在報告說明 (labels are 0–24 without 9; remap them)。
- **輸出 Output**：報告 §2 兩張逐層表（層名、輸出形狀、參數個數、計算式），以及兩個模型的總參數數；另寫 3–6 句說明為何 CNN 能用較少參數處理影像，以及最後一層卷積輸出的感受野大約多大。
- **限制 Constraints**：表格中的數字必須和程式印出的實際參數數一致（例如 PyTorch `sum(p.numel() for p in model.parameters())`），不一致時須說明原因。

### 第 2 題：資料準備與分割 Task 2: Data Preparation & Splitting（`code/data.py`）

*Load the Kaggle CSV files and build a stratified 70/15/15 train/validation/held-out test split (seed 42) shared by both models.*


- **任務 Task**：下載 Kaggle 競賽資料，撰寫一致的讀取與前處理流程，切出訓練／驗證／測試集。
- **輸入 Input**：Kaggle 競賽 **Data** 分頁的 `train_data.csv`（每列第 1 個數字是類別編號，後面 784 個是 0–255 的像素值）與 `test_data.csv`（沒有類別編號）。
- **輸出 Output**：
  - 從有標籤的訓練資料以**分層抽樣 (stratified sampling)**切成 訓練／驗證／自留測試 = 70%／15%／15%，隨機種子固定 42；三組不得共用影像。
  - 報告列出各類別在三組中的筆數表。
  - `hw02/figures/samples.png`：每個類別至少 4 張樣本（把 784 維還原成 $28\times28$ 顯示），標示類別名稱。
- **限制 Constraints**：MLP 與 CNN 必須使用**完全相同**的分割與前處理（例如都把像素除以 255 或做相同的標準化）。若使用資料增強，兩個模型必須同時使用或同時不用，並在報告說明。

### 第 3 題：訓練 MLP 與 CNN Task 3: Training the MLP and the CNN（`code/models.py`、`code/train.py`）

*Train both models with the same optimizer, budget and model-selection rule, over 3 seeds, and report accuracy and macro-F1 on the held-out test set.*


- **任務 Task**：以相同的最佳化器、學習率搜尋範圍、batch size 與 epoch 上限，分別訓練 MLP 與 CNN；以驗證集選擇超參數與最佳 epoch（可用提前停止 early stopping，參考 [Early Stopping](../../lectures/lec04-kp10-early-stopping.md)）。
- **輸入介面 Interface**：`python code/train.py --model mlp|cnn --seed <int>`（或等價方式，在 `code/README.md` 說明）。
- **輸出 Output**：
  - `hw02/figures/loss_curves.png`：兩個模型的訓練／驗證 loss 與 accuracy 曲線（需有圖例與座標軸標籤）。
  - `hw02/figures/confusion_matrices.png`：兩個模型在**自留測試集 (held-out test set)**上的混淆矩陣 (confusion matrix)（相同色階）。
  - 報告表格：兩個模型的參數數、訓練時間、測試 accuracy、macro-F1。
  - 每個模型至少用 **3 個不同的初始化種子**訓練，報告平均 ± 標準差 (mean ± std)。
- **限制 Constraints**：只用訓練集更新權重、驗證集調參、自留測試集最後評估一次。使用 PyTorch 實作（與競賽規定一致），允許使用標準層（`nn.Linear`、`nn.Conv2d` 等），**不得使用預訓練權重或現成的影像分類模型**（如 torchvision ResNet）。

### 第 4 題：公平比較與平移穩健性 Task 4: Fair Comparison & Shift Robustness（`code/robustness.py`）

*Add a parameter-matched MLP, then measure how accuracy changes when test images are shifted by 0–4 pixels.*


- **任務 A（參數量對照 parameter-matched baseline）**：再設計一個 MLP，使其參數數量與你的 CNN 相近（差距 ≤ 20%），訓練並比較，討論差異來自「架構」還是「參數量」。
- **任務 B（平移測試 shift test）**：把自留測試集影像分別水平／垂直平移 $0, 1, 2, 3, 4$ 像素（空出的部分補 0），不重新訓練，量測兩個模型的 accuracy 變化。
- **輸出 Output**：`hw02/figures/shift_robustness.png`（橫軸平移像素數、縱軸 accuracy，MLP 與 CNN 各一條線，需有圖例），以及三個模型（MLP、參數對照 MLP、CNN）的彙整表；至少 4 句以數據支持的分析，連結到參數共享、平移等變性與池化。
- **限制 Constraints**：平移測試不得用來調整模型；不要事先假定 CNN 一定贏，請依數據說話。

### 第 5 題：Kaggle 提交、錯誤分析與反思 Task 5: Kaggle Submission, Error Analysis & Reflection（`report.md` §4）

*Submit predictions to the class competition under your student ID as the team name, compare with the class and 2019 leaderboards, and analyse misclassified samples.*


- **任務 Task**：用你最佳的模型預測 `test_data.csv`，依 `SampleSubmission.csv` 的格式（第 1 欄流水號、第 2 欄預測的類別編號）產生 `submission.csv`，提交到課程競賽（**Team Name 必須是學號**），並與本班排行榜 [https://www.kaggle.com/competitions/idl115-hgr-2026/leaderboard](https://www.kaggle.com/competitions/idl115-hgr-2026/leaderboard) 及 2019 年舊版排行榜 [https://www.kaggle.com/competitions/hgr/leaderboard](https://www.kaggle.com/competitions/hgr/leaderboard) 比較（2019 年 Private 榜第 1 名為 0.99953，前 5 名都在 0.995 以上）；挑出自留測試集中分錯的樣本做錯誤分析。
- **輸出 Output**：
  - 報告附 Kaggle 提交結果截圖（要看得到隊名＝學號與 Public score），並說明你在本班排行榜的位置。Public 榜約用 40% 測試資料，Private 榜用其餘 60%，於 2027-01-01 公布；你可以在截止前選定最多 2 個 final submissions。
  - `hw02/figures/misclassified.png`：至少 8 張分錯的樣本，標示真實與預測類別。
  - 6–10 句討論：哪些手勢最容易混淆、可能原因、MLP 與 CNN 的錯誤型態有何不同、你的實驗有哪些限制。
- **限制 Constraints**：不得用 Kaggle 分數或自留測試集反覆挑選超參數；`submission.csv` 不必放進 Repo（可放），但產生它的程式必須在 `code/` 中。

## 資料與環境 Data & Environment

- **資料來源／授權 Source & license**：Kaggle 課程競賽 IDL115 Hand Gesture Recognition 2026（資料下載頁 [https://www.kaggle.com/competitions/idl115-hgr-2026/data](https://www.kaggle.com/competitions/idl115-hgr-2026/data)），包含 `train_data.csv`、`test_data.csv`、`SampleSubmission.csv` 三個檔案。需以個人 Kaggle 帳號加入競賽並同意競賽規則後，從 **Data** 分頁下載；資料只限本課程作業使用，依該競賽規則處理。**請勿把原始資料集推送到 GitHub**（在 `.gitignore` 排除 `data/`），`code/README.md` 寫明下載方式與放置路徑。
- **環境 Environment**：Python 3.9+、PyTorch、NumPy、Matplotlib、scikit-learn（只用於分割與指標計算）。`hw02/requirements.txt` 明列實際使用版本。
- **運算資源 Compute**：$28\times28$ 灰階影像很小，兩個模型在一般筆電 CPU 上幾分鐘內即可訓練完成；可使用免費的 Google Colab／Kaggle Notebook GPU，但不得要求付費服務。報告記錄使用的硬體與每個模型的訓練時間。
- **隨機性 Randomness**：資料分割種子固定為 42；模型初始化與 mini-batch 打亂使用可重現的種子並註明。

## 操作指引 Workflow

1. 在個人 Private Repo（[課程作業範本](https://github.com/ndhuccc/idl-2026-hw-template)）建立 `hw02/`，保留 `report.md`、`code/`、`figures/`。
2. 註冊／登入 Kaggle，用課程提供的邀請連結（見 LabTube 作業說明或課堂／e 學苑公告）加入競賽並同意規則；**立刻到 [https://www.kaggle.com/competitions/idl115-hgr-2026/team](https://www.kaggle.com/competitions/idl115-hgr-2026/team) 把 Team Name 改成學號**；再到 [https://www.kaggle.com/competitions/idl115-hgr-2026/data](https://www.kaggle.com/competitions/idl115-hgr-2026/data) 按 **Download All** 下載資料到 `hw02/data/`（不要 commit）。
3. 先完成第 1 題的架構設計與逐層計算，再寫 `models.py`，印出實際參數數核對。
4. 寫 `data.py` 完成分割與前處理，產生 `samples.png`。
5. 用 `train.py` 訓練兩個模型（各 3 個種子），保存最佳權重與曲線。
6. 執行 `robustness.py` 完成參數對照與平移測試。
7. 產生 `submission.csv` 並提交 Kaggle，截圖放入 `figures/`；完成錯誤分析與「AI 使用聲明與引用」。
8. 在個人 Repo 根目錄執行 `python tools/check_structure.py hw02`，排除 FAIL；以多次有意義的 commit 紀錄進度。
9. 截止前執行 `git tag hw02-submit`、`git push origin hw02-submit`；到 LabTube 登記作業並上傳執行結果圖，不上傳程式碼。
10. 截止後依課程公告參加理解測驗。

## 繳交內容 Deliverables

- `hw02/report.md`：§1 摘要；§2 架構、輸出尺寸與參數計算；§3 資料分割、訓練結果、表格與圖；§4 公平比較、平移測試、Kaggle 結果與錯誤分析；末尾「AI 使用聲明與引用」。
- `hw02/code/data.py`、`models.py`、`train.py`、`robustness.py`、`predict.py`（產生 `submission.csv`），及 `hw02/code/README.md`。
- `hw02/requirements.txt`、`.gitignore`（排除資料與大型權重檔）。
- `hw02/figures/` 下五張指定圖：`samples.png`、`loss_curves.png`、`confusion_matrices.png`、`shift_robustness.png`、`misclassified.png`，以及 Kaggle 提交截圖（允許多面板圖）。
- 執行結果圖另依 LabTube 規範上傳；**程式碼只存放 Private Repo**。

## 評分標準 Rubric

本課程每份作業一律使用固定的三個面向與點數（40／35／25）。下表「優／可／待加強」的分數是參考點，可給 0 到該面向滿分的任何整數；作品落在兩個等級描述之間時，給介於這兩個參考點之間的整數。AI 評分與教師複核只閱讀繳交的程式碼、報告、圖表、檔案與 git 提交紀錄（commit log），不執行學生程式。重現性只看標籤 `hw02-submit` 指向的版本，以及該版本之前有改到 `hw02/` 的 commit。提交紀錄要求同 [作業總說明](../README.md) §4.3；有 AI 協助的 commit 須依 [課綱的生成式 AI 使用政策](../../syllabus.md) 記錄四欄。

| 面向 Criterion（配分） | 優 Excellent | 可 Adequate | 待加強 Needs work |
|---|---|---|---|
| 推導正確性 (40) | **40**：§2 兩個模型逐層形狀與參數數完整且計算式正確，與程式印出的數字一致；正確說明參數共享、稀疏連接與感受野 | **28**：主要計算正確，但缺一個模型的逐層表、計算式、與程式的核對或概念說明 | **10**：輸出尺寸或參數數有多處關鍵錯誤，或只貼程式輸出而無計算過程 |
| 實驗與圖表 (35) | **35**：兩個模型在相同分割與預算下完成多種子訓練，五張指定圖、參數對照 MLP、平移測試、Kaggle 結果（或說明）與錯誤分析齊全，標示清楚且討論引用具體數據 | **25**：主要訓練結果、表格和圖存在，但少一項輔助比較（如參數對照、平移測試或多種子）、必要標示，或部分解釋未連結數據 | **10**：主要實驗或重要圖表顯著缺漏、比較條件不公平，或解釋與數據明顯矛盾 |

### 重現性（25，比例計分）Reproducibility

重現性分數 = 四捨五入( (環境與追溯 + 提交紀錄 + AI commit 四欄) ÷ 3 × 25 )，小數部分剛好 0.5 時進位。

**環境與追溯 Environment & traceability**（優 = 1，差一點 = 0.5，不足 = 0）

- **優（1）**：`code/README.md` 提供資料下載與放置方式、執行指令、分割、種子、版本及輸出路徑；`requirements.txt`、圖表、報告和程式設定一致，可由靜態檢視追溯結果。
- **差一點（0.5）**：主要檔案齊備且設定可追溯，但版本、種子、分割說明、資料取得方式、執行指令或報告一致性缺少其中一項。
- **不足（0）**：缺少關鍵程式或執行說明，無法判斷實驗如何產生。

**提交紀錄 Commit history**（優 = 1，差一點 = 0.5，不足 = 0）

- **優（1）**：有改到 `hw02/` 的 commit 為多次、有意義的逐步提交，訊息看得出改了什麼。
- **差一點（0.5）**：commit 多於一次，但訊息多半空泛，或仍有一次 commit 放入絕大部分成品。
- **不足（0）**：實質上只有一次大量 commit，或無法看出開發過程。

**AI commit 四欄 AI commit fields**（完成比例，0–1）

此項 =（四欄 `AI-Tool`、`AI-Prompt`、`AI-Reason`、`Human-Judgment` 都寫齊且對應該次修改的有 AI 協助 commit 數）÷（有 AI 協助的 commit 數）。報告寫「本作業未使用生成式 AI」且 commit 訊息也未顯示使用 AI 時，此項 = 1。報告或 commit 訊息顯示有使用 AI，但沒有任何 commit 寫了這四欄，此項 = 0。報告聲明與 commit 訊息互相矛盾時，視同有 AI 協助卻未依格式記錄。

作業 Rubric 分數 = 三個面向得分合計（滿分 100）；完全沒有繳交該面向的內容則該面向為 0。另依 [課程作業總說明](../README.md) §6.1，以作業理解測驗得分率調整最終作業分數。遲交依課綱規範處理。

## 常見錯誤 Common Pitfalls

- Kaggle 的 Team Name 沒改成學號，排行榜上認不出是誰，該次提交不予計分 (team name is not your student ID)。
- MLP 與 CNN 使用不同的影像尺寸、正規化或資料分割，導致比較不公平。
- 卷積輸出尺寸忘了 padding／stride，或參數數漏算 bias；表格數字與程式印出的不一致。
- 用自留測試集或 Kaggle 分數挑選學習率、epoch 或架構。
- 只訓練一次就下結論，沒有多種子的平均與標準差。
- 把 CNN 較好的結果直接歸因於「卷積」，忽略參數量與訓練預算的差異；或不看數據就斷定 CNN 一定贏。
- 準確率都接近 99% 時只比 accuracy 而不看混淆矩陣與錯誤樣本；平移測試時讓影像換行繞回（wrap-around）而不是補 0，或平移後又重新訓練。
- 把 Kaggle 原始資料或大型權重檔 commit 到 Repo。
- 混淆矩陣兩個模型用不同色階，卻直接並排比較。
- 只用一次大量 commit 交入全部 `hw02/`，或有 AI 協助的 commit 沒有寫齊四欄。

## 生成式 AI 使用聲明 GenAI Disclosure

本課程允許使用 AI 工具，但學生必須能解釋並檢驗所有使用的程式；`report.md` 末尾請以「AI 使用聲明與引用」列明工具／來源、目的、驗證方式。沒有使用 AI 亦要明寫「本作業未使用生成式 AI」。如某次 commit 使用 AI，依 [課綱政策](../../syllabus.md) 於提交訊息記錄 `AI-Tool`、`AI-Prompt`、`AI-Reason`、`Human-Judgment` 四欄，並保留多次有意義的 commit。參考 Kaggle 公開 Notebook 時，也必須在聲明中列出連結並說明你改了什麼。
