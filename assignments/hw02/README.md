# HW 02 — MLP vs. CNN：手勢影像辨識效果比較 Hand Gesture Recognition

> HW 02 — MLP vs. CNN: comparing the effectiveness of an MLP and a CNN on hand gesture image recognition

| 項目 Item | 內容 Content |
|---|---|
| 發佈日 | 2026-12-10 |
| 截止日 | 2026-12-31（23:59，台北時間）(23:59, Taipei time) |
| 繳交方式 | 個人 Private Repo `idl-2026-hw-<學號>` 的 `hw02/`，邀請 `ndhuccc` 為協作者，截止前推送 `hw02-submit` 標籤；詳見 [作業總說明](../README.md)，並於 LabTube 登記作業目錄、上傳結果圖 <br>*Submission: your personal Private Repo `idl-2026-hw-<student ID>`, folder `hw02/`; invite `ndhuccc` as a collaborator and push the `hw02-submit` tag before the deadline; see the [assignment guide](../README.md), and register the assignment on LabTube and upload the result figures.* |
| 配分 | 100 |
| 對應單元 | 卷積神經網路 Convolutional Neural Networks |
| 預計花費 | 約 10–14 小時 (about 10–14 hours) |

表中第一欄的項目依序為：發佈日 (release date)、截止日 (due date)、繳交方式 (submission)、配分 (points)、對應單元 (course unit)、預計花費 (estimated time)。

The labels in the first column are, in order: 發佈日 (release date), 截止日 (due date), 繳交方式 (submission), 配分 (points), 對應單元 (course unit) and 預計花費 (estimated time).

## 課程競賽與 Kaggle 連結（Class competition and Kaggle links）

- 課程競賽：Kaggle「IDL115 Hand Gesture Recognition 2026」（本課程專用、需用邀請連結加入），24 類手勢、$28\times28$ 灰階影像，以準確率評分，截止 2026-12-31 23:59（台北時間）。

    Class competition: the Kaggle competition "IDL115 Hand Gesture Recognition 2026" (private to this course; join through the invitation link), 24 gesture classes, $28\times28$ grayscale images, scored by accuracy, closing on 2026-12-31 23:59 (Taipei time).

- **⚠️ 隊名必須是學號**：加入競賽後、第一次提交前，到 Team 分頁 [https://www.kaggle.com/competitions/idl115-hgr-2026/team](https://www.kaggle.com/competitions/idl115-hgr-2026/team) 把 Team Name 改成你的學號（例如 `410xxxxxx`）。**Leaderboard 上看不到學號的提交一律不予計分。** 每人一隊，不可組隊；每天最多提交 5 次。

    **Your Team Name MUST be your student ID.** After joining the competition and before your first submission, open the Team tab and change the Team Name to your student ID (for example `410xxxxxx`). **Submissions whose student ID cannot be seen on the leaderboard are not scored.** Each person forms one team (no teaming up), with at most 5 submissions per day.

- **Kaggle 連結**（可直接複製網址）：

    - 加入競賽：邀請連結不公開，請見 LabTube 作業說明或課堂／e 學苑公告

    - 競賽首頁：[https://www.kaggle.com/competitions/idl115-hgr-2026](https://www.kaggle.com/competitions/idl115-hgr-2026)

    - 隊名設定：[https://www.kaggle.com/competitions/idl115-hgr-2026/team](https://www.kaggle.com/competitions/idl115-hgr-2026/team)

    - 資料下載：[https://www.kaggle.com/competitions/idl115-hgr-2026/data](https://www.kaggle.com/competitions/idl115-hgr-2026/data)

    - 排行榜：[https://www.kaggle.com/competitions/idl115-hgr-2026/leaderboard](https://www.kaggle.com/competitions/idl115-hgr-2026/leaderboard)

    - 我的提交：[https://www.kaggle.com/competitions/idl115-hgr-2026/submissions](https://www.kaggle.com/competitions/idl115-hgr-2026/submissions)

    - 2019 年舊版競賽（僅供比較）：[https://www.kaggle.com/competitions/hgr/leaderboard](https://www.kaggle.com/competitions/hgr/leaderboard)

- **Kaggle links** (you can copy the URLs):

    - Join: the invitation link is not published here; see the LabTube assignment page or the class announcement

    - Competition home: [https://www.kaggle.com/competitions/idl115-hgr-2026](https://www.kaggle.com/competitions/idl115-hgr-2026)

    - Team name setting: [https://www.kaggle.com/competitions/idl115-hgr-2026/team](https://www.kaggle.com/competitions/idl115-hgr-2026/team)

    - Data download: [https://www.kaggle.com/competitions/idl115-hgr-2026/data](https://www.kaggle.com/competitions/idl115-hgr-2026/data)

    - Leaderboard: [https://www.kaggle.com/competitions/idl115-hgr-2026/leaderboard](https://www.kaggle.com/competitions/idl115-hgr-2026/leaderboard)

    - My submissions: [https://www.kaggle.com/competitions/idl115-hgr-2026/submissions](https://www.kaggle.com/competitions/idl115-hgr-2026/submissions)

    - 2019 edition (for comparison only): [https://www.kaggle.com/competitions/hgr/leaderboard](https://www.kaggle.com/competitions/hgr/leaderboard)

## 學習目標（Learning objectives）

完成後你能：

After this assignment you will be able to:

1. 說明「把影像攤平後餵給 MLP」與「卷積神經網路 CNN」在連接方式、參數數量與歸納偏置上的差異（對應 [CNN vs. Flatten MLP](../../lectures/lec06-kp01-cnn-vs-flatten-mlp.md) 與 [稀疏連接與參數共享](../../lectures/lec06-kp04-sparse-connectivity-parameter-sharing.md)）。

    Explain how a flattened-input MLP and a CNN differ in connectivity, parameter count and inductive bias (see [CNN vs. Flatten MLP](../../lectures/lec06-kp01-cnn-vs-flatten-mlp.md) and [sparse connectivity and parameter sharing](../../lectures/lec06-kp04-sparse-connectivity-parameter-sharing.md)).

2. 正確計算卷積層與池化層的輸出尺寸和參數個數（對應 [Stride、通道、Padding 與輸出尺寸](../../lectures/lec06-kp06-stride-channels-padding-output-size.md)）。

    Compute output shapes and parameter counts of convolution and pooling layers correctly (see [stride, channels, padding and output size](../../lectures/lec06-kp06-stride-channels-padding-output-size.md)).

3. 在同一份手勢影像資料、相同的分割與訓練預算下，訓練 MLP 與 CNN 並以多項指標做公平比較（對應 [資料分割](../../lectures/lec04-kp01-data-splits-and-cheating.md)）。

    Train both models on the same gesture image data, with the same split and training budget, and compare them fairly with several metrics (see [data splits](../../lectures/lec04-kp01-data-splits-and-cheating.md)).

4. 以平移測試驗證 CNN 的平移等變性／池化不變性，並以證據解釋兩種模型的表現差異（對應 [平移等變性](../../lectures/lec06-kp05-translation-equivariance.md) 與 [池化與不變性](../../lectures/lec06-kp08-pooling-invariance-downsampling.md)）。

    Use shift tests to check the CNN's translation equivariance and pooling invariance, and explain with evidence why the two models behave differently (see [translation equivariance](../../lectures/lec06-kp05-translation-equivariance.md) and [pooling and invariance](../../lectures/lec06-kp08-pooling-invariance-downsampling.md)).

## 背景與先備知識（Background and prerequisites）

手勢辨識是典型的影像分類問題：輸入一張手部影像，輸出它屬於哪一種手勢。

Hand gesture recognition is a typical image classification problem: the input is an image of a hand, and the output is the gesture it belongs to.

**MLP 的做法**是把 $H\times W\times C$ 的影像攤平成長度 $HWC$ 的向量，每個隱藏單元都連到所有像素（全連接 fully connected）；同一個手勢只要在畫面中移動幾個像素，輸入向量就完全不同。**CNN 的做法**是用小卷積核在影像上滑動，同一組權重在每個位置共用（參數共享 parameter sharing），每個輸出只看局部區域（稀疏連接 sparse connectivity），再以池化 (pooling) 降低解析度。

**The MLP approach** flattens an $H\times W\times C$ image into a vector of length $HWC$, and every hidden unit connects to every pixel (fully connected). If the same gesture shifts by just a few pixels in the frame, the input vector becomes completely different. **The CNN approach** slides a small convolution kernel across the image; the same set of weights is shared at every position (parameter sharing), each output sees only a local region (sparse connectivity), and pooling then lowers the resolution.

卷積層輸出尺寸 Conv output size（每個空間維度）：

The output size of a convolution layer (per spatial dimension):

$$
O=\left\lfloor\frac{I+2P-K}{S}\right\rfloor+1
$$

其中 $I$ 為輸入尺寸、$K$ 為卷積核大小、$P$ 為 padding、$S$ 為 stride。一層 $C_{in}\to C_{out}$、核大小 $K\times K$ 的卷積層參數個數為 $C_{out}(K^2C_{in}+1)$；一層 $n_{in}\to n_{out}$ 的全連接層為 $n_{out}(n_{in}+1)$。

Here $I$ is the input size, $K$ the kernel size, $P$ the padding and $S$ the stride. A convolution layer $C_{in}\to C_{out}$ with a $K\times K$ kernel has $C_{out}(K^2C_{in}+1)$ parameters; a fully connected layer $n_{in}\to n_{out}$ has $n_{out}(n_{in}+1)$.

多類別分類使用 softmax 輸出與交叉熵 (cross-entropy) $L_{\mathrm{CE}}=-\frac{1}{m}\sum_{i=1}^m\log\hat p_{i,y_i}$。

Multi-class classification uses a softmax output and cross-entropy $L_{\mathrm{CE}}=-\frac{1}{m}\sum_{i=1}^m\log\hat p_{i,y_i}$.

先備知識 Prerequisites：HW01 的 MLP 與反向傳播、mini-batch 訓練、訓練／驗證／測試集的用途、卷積與池化（第 6 講）。

Prerequisites: the MLP and backpropagation of HW01, mini-batch training, the roles of the training/validation/test sets, and convolution and pooling (Lecture 6).

## 題目（Tasks）

> **不按題目分配個別分數 (no per-task points)。** 第 1–5 題對應「實驗與圖表」（第 1 題的逐層形狀與參數數併入此項）；Kaggle 準確率對應「準確率」；程式、設定、執行說明、提交紀錄與 AI commit 四欄對應「重現性」。統一依下方 Rubric 評分。

> **No points are assigned to individual tasks.** Tasks 1–5 map to "Experiments & figures" (the layer-by-layer shapes and parameter counts of Task 1 are part of this criterion); the Kaggle accuracy maps to "Accuracy"; code, configuration, run instructions, commit history and the four AI-commit fields map to "Reproducibility". Everything is graded with the Rubric below.

### 第 1 題：架構設計、輸出尺寸與參數計算（`report.md` §2）（Task 1: Architecture, output shapes and parameter counts, `report.md` §2）

- **任務**：設計一個 MLP 與一個 CNN，輸入都是 Kaggle 提供的 $28\times28$ 灰階影像（MLP 吃攤平後的 784 維向量，CNN 吃 $1\times28\times28$ 張量）。逐層列出兩個模型的張量形狀與參數個數，並寫出計算過程。

    **Task**: Design an MLP and a CNN whose input is the $28\times28$ grayscale images provided by Kaggle (the MLP takes the flattened 784-dimensional vector; the CNN takes a $1\times28\times28$ tensor). List the tensor shape and parameter count of every layer of both models, and show the calculation.

- **架構要求**：

    **Architecture**:

    - **MLP**：攤平輸入後至少 2 個隱藏層（例如 `784–512–128–24`），隱藏層使用 ReLU。

        **MLP**: after flattening, at least 2 hidden layers (for example `784–512–128–24`), with ReLU in the hidden layers.

    - **CNN**：至少 2 個「卷積 + ReLU + 池化」區塊，後接全連接分類層（LeNet 式骨架即可，參考 [LeNet](../../lectures/lec06-kp10-lenet-cnn-skeleton.md)）。

        **CNN**: at least 2 "convolution + ReLU + pooling" blocks followed by fully connected classification layers (a LeNet-style skeleton is enough; see [LeNet](../../lectures/lec06-kp10-lenet-cnn-skeleton.md)).

    - 輸出層為 24 類 softmax。注意：類別編號是 0–24 但**沒有 9**（共 24 類，編號不連續），請先把標籤重新對應到 0–23 再訓練，預測時再對應回原編號，並在報告說明 (labels are 0–24 without 9; remap them)。

        The output layer is a 24-class softmax. Note: the class labels range over 0–24 but **there is no 9** (24 classes, labels not contiguous). Remap the labels to 0–23 before training, map predictions back to the original labels, and explain this in the report.

- **輸出**：報告 §2 兩張逐層表（層名、輸出形狀、參數個數、計算式），以及兩個模型的總參數數；另寫 3–6 句說明為何 CNN 能用較少參數處理影像，以及最後一層卷積輸出的感受野大約多大。

    **Output**: in report §2, two layer-by-layer tables (layer name, output shape, parameter count, formula) and the total parameter count of each model; plus 3–6 sentences explaining why a CNN can process images with fewer parameters, and roughly how large the receptive field of the last convolution output is.

- **限制**：表格中的數字必須和程式印出的實際參數數一致（例如 PyTorch `sum(p.numel() for p in model.parameters())`），不一致時須說明原因。

    **Constraints**: the numbers in the tables must match the parameter counts actually printed by your code (for example PyTorch `sum(p.numel() for p in model.parameters())`); explain any mismatch.

### 第 2 題：資料準備與分割（`code/data.py`）（Task 2: Data preparation and splitting, `code/data.py`）

- **任務**：下載 Kaggle 競賽資料，撰寫一致的讀取與前處理流程，切出訓練／驗證／測試集。

    **Task**: Download the Kaggle competition data, write a consistent loading and preprocessing pipeline, and split the data into training, validation and test sets.

- **輸入**：Kaggle 競賽 **Data** 分頁的 `train_data.csv`（每列第 1 個數字是類別編號，後面 784 個是 0–255 的像素值）與 `test_data.csv`（沒有類別編號）。

    **Input**: `train_data.csv` from the competition's **Data** tab (the first number of each row is the class label, followed by 784 pixel values in 0–255) and `test_data.csv` (no class label).

- **輸出**：

    **Output**:

    - 從有標籤的訓練資料以**分層抽樣 (stratified sampling)**切成 訓練／驗證／自留測試 = 70%／15%／15%，隨機種子固定 42；三組不得共用影像。

        Split the labeled training data by **stratified sampling** into training / validation / held-out test = 70% / 15% / 15% with random seed fixed at 42; the three sets must not share any image.

    - 報告列出各類別在三組中的筆數表。

        The report lists the number of samples of each class in the three sets.

    - `hw02/figures/samples.png`：每個類別至少 4 張樣本（把 784 維還原成 $28\times28$ 顯示），標示類別名稱。

        `hw02/figures/samples.png`: at least 4 sample images per class (restore the 784 values to $28\times28$ for display), labeled with the class name.

- **限制**：MLP 與 CNN 必須使用**完全相同**的分割與前處理（例如都把像素除以 255 或做相同的標準化）。若使用資料增強，兩個模型必須同時使用或同時不用，並在報告說明。

    **Constraints**: the MLP and the CNN must use **exactly the same** split and preprocessing (for example, both divide pixels by 255 or apply the same standardization). If you use data augmentation, both models must use it or both must not, and the report must say so.

### 第 3 題：訓練 MLP 與 CNN（`code/models.py`、`code/train.py`）（Task 3: Training the MLP and the CNN, `code/models.py`, `code/train.py`）

- **任務**：以相同的最佳化器、學習率搜尋範圍、batch size 與 epoch 上限，分別訓練 MLP 與 CNN；以驗證集選擇超參數與最佳 epoch（可用提前停止 early stopping，參考 [Early Stopping](../../lectures/lec04-kp10-early-stopping.md)）。

    **Task**: Train the MLP and the CNN with the same optimizer, learning-rate search range, batch size and epoch limit; choose hyperparameters and the best epoch on the validation set (early stopping is allowed; see [Early Stopping](../../lectures/lec04-kp10-early-stopping.md)).

- **輸入介面**：`python code/train.py --model mlp|cnn --seed <int>`（或等價方式，在 `code/README.md` 說明）。

    **Interface**: `python code/train.py --model mlp|cnn --seed <int>` (or an equivalent, described in `code/README.md`).

- **輸出**：

    **Output**:

    - `hw02/figures/loss_curves.png`：兩個模型的訓練／驗證 loss 與 accuracy 曲線（需有圖例與座標軸標籤）。

        `hw02/figures/loss_curves.png`: training/validation loss and accuracy curves of both models (with legends and axis labels).

    - `hw02/figures/confusion_matrices.png`：兩個模型在**自留測試集 (held-out test set)**上的混淆矩陣 (confusion matrix)（相同色階）。

        `hw02/figures/confusion_matrices.png`: the confusion matrices of both models on the **held-out test set**, using the same color scale.

    - 報告表格：兩個模型的參數數、訓練時間、測試 accuracy、macro-F1。

        Report table: parameter count, training time, test accuracy and macro-F1 of both models.

    - 每個模型至少用 **3 個不同的初始化種子**訓練，報告平均 ± 標準差 (mean ± std)。

        Train each model with **at least 3 different initialization seeds** and report mean ± standard deviation.

- **限制**：只用訓練集更新權重、驗證集調參、自留測試集最後評估一次。使用 PyTorch 實作（與競賽規定一致），允許使用標準層（`nn.Linear`、`nn.Conv2d` 等），**不得使用預訓練權重或現成的影像分類模型**（如 torchvision ResNet）。

    **Constraints**: update weights with the training set only, tune with the validation set only, and evaluate on the held-out test set once at the end. Implement in PyTorch (as the competition requires); standard layers (`nn.Linear`, `nn.Conv2d`, etc.) are allowed, but **pretrained weights and ready-made image classification models (such as torchvision ResNet) are not**.

### 第 4 題：公平比較與平移穩健性（`code/robustness.py`）（Task 4: Fair comparison and shift robustness, `code/robustness.py`）

- **任務 A（參數量對照）**：再設計一個 MLP，使其參數數量與你的 CNN 相近（差距 ≤ 20%），訓練並比較，討論差異來自「架構」還是「參數量」。

    **Task A (parameter-matched baseline)**: design another MLP whose parameter count is close to your CNN's (difference ≤ 20%), train and compare it, and discuss whether the difference comes from the architecture or from the parameter count.

- **任務 B（平移測試）**：把自留測試集影像分別水平／垂直平移 $0, 1, 2, 3, 4$ 像素（空出的部分補 0），不重新訓練，量測兩個模型的 accuracy 變化。

    **Task B (shift test)**: shift the held-out test images horizontally and vertically by $0, 1, 2, 3, 4$ pixels (fill the vacated area with 0), without retraining, and measure how the accuracy of the models changes.

- **輸出**：`hw02/figures/shift_robustness.png`（橫軸平移像素數、縱軸 accuracy，MLP 與 CNN 各一條線，需有圖例），以及三個模型（MLP、參數對照 MLP、CNN）的彙整表；至少 4 句以數據支持的分析，連結到參數共享、平移等變性與池化。

    **Output**: `hw02/figures/shift_robustness.png` (x-axis: shift in pixels; y-axis: accuracy; one line each for the MLP and the CNN, with a legend), a summary table of the three models (MLP, parameter-matched MLP, CNN), and at least 4 sentences of data-supported analysis linked to parameter sharing, translation equivariance and pooling.

- **限制**：平移測試不得用來調整模型；不要事先假定 CNN 一定贏，請依數據說話。

    **Constraints**: the shift test must not be used to tune the models; do not assume in advance that the CNN wins—let the data speak.

### 第 5 題：Kaggle 提交、錯誤分析與反思（`report.md` §4）（Task 5: Kaggle submission, error analysis and reflection, `report.md` §4）

- **任務**：用你最佳的模型預測 `test_data.csv`，依 `SampleSubmission.csv` 的格式（第 1 欄流水號、第 2 欄預測的類別編號）產生 `submission.csv`，提交到課程競賽（**Team Name 必須是學號**），並與本班排行榜 [https://www.kaggle.com/competitions/idl115-hgr-2026/leaderboard](https://www.kaggle.com/competitions/idl115-hgr-2026/leaderboard) 及 2019 年舊版排行榜 [https://www.kaggle.com/competitions/hgr/leaderboard](https://www.kaggle.com/competitions/hgr/leaderboard) 比較（2019 年 Private 榜第 1 名為 0.99953，前 5 名都在 0.995 以上）；挑出自留測試集中分錯的樣本做錯誤分析。

    **Task**: Predict `test_data.csv` with your best model, produce `submission.csv` in the format of `SampleSubmission.csv` (column 1: the running index; column 2: the predicted class label), and submit it to the class competition (**the Team Name must be your student ID**). Compare with the class leaderboard [https://www.kaggle.com/competitions/idl115-hgr-2026/leaderboard](https://www.kaggle.com/competitions/idl115-hgr-2026/leaderboard) and the 2019 leaderboard [https://www.kaggle.com/competitions/hgr/leaderboard](https://www.kaggle.com/competitions/hgr/leaderboard) (in 2019 the Private leaderboard's first place scored 0.99953, and the top 5 were all above 0.995). Pick misclassified samples from the held-out test set for error analysis.

- **輸出**：

    **Output**:

    - 報告附 Kaggle 提交結果截圖（要看得到隊名＝學號與 Public score），並說明你在本班排行榜的位置。Public 榜約用 40% 測試資料，Private 榜用其餘 60%，於 2027-01-01 公布；你可以在截止前選定最多 2 個 final submissions。

        Attach a screenshot of your Kaggle submission in the report (the team name = student ID and the Public score must be visible) and state your position on the class leaderboard. The Public leaderboard uses about 40% of the test data and the Private leaderboard the other 60%, to be announced on 2027-01-01; before the deadline you may select up to 2 final submissions.

    - `hw02/figures/misclassified.png`：至少 8 張分錯的樣本，標示真實與預測類別。

        `hw02/figures/misclassified.png`: at least 8 misclassified samples, labeled with the true and predicted classes.

    - 6–10 句討論：哪些手勢最容易混淆、可能原因、MLP 與 CNN 的錯誤型態有何不同、你的實驗有哪些限制。

        A 6–10 sentence discussion: which gestures are most easily confused and why, how the error patterns of the MLP and the CNN differ, and what the limitations of your experiments are.

- **限制**：不得用 Kaggle 分數或自留測試集反覆挑選超參數；`submission.csv` 不必放進 Repo（可放），但產生它的程式必須在 `code/` 中。

    **Constraints**: do not repeatedly tune hyperparameters with the Kaggle score or the held-out test set; `submission.csv` need not be placed in the repo (it may be), but the code that produces it must be in `code/`.

## 資料與環境（Data and environment）

- **資料來源／授權**：Kaggle 課程競賽 IDL115 Hand Gesture Recognition 2026（資料下載頁 [https://www.kaggle.com/competitions/idl115-hgr-2026/data](https://www.kaggle.com/competitions/idl115-hgr-2026/data)），包含 `train_data.csv`、`test_data.csv`、`SampleSubmission.csv` 三個檔案。需以個人 Kaggle 帳號加入競賽並同意競賽規則後，從 **Data** 分頁下載；資料只限本課程作業使用，依該競賽規則處理。**請勿把原始資料集推送到 GitHub**（在 `.gitignore` 排除 `data/`），`code/README.md` 寫明下載方式與放置路徑。

    **Source & license**: the Kaggle class competition IDL115 Hand Gesture Recognition 2026 (data page [https://www.kaggle.com/competitions/idl115-hgr-2026/data](https://www.kaggle.com/competitions/idl115-hgr-2026/data)), with three files: `train_data.csv`, `test_data.csv` and `SampleSubmission.csv`. Join the competition with your personal Kaggle account, accept the competition rules, and download from the **Data** tab; the data may be used only for this course's assignment and is handled under the competition rules. **Do not push the raw dataset to GitHub** (exclude `data/` in `.gitignore`); `code/README.md` states how to download it and where to place it.

- **環境**：Python 3.9+、PyTorch、NumPy、Matplotlib、scikit-learn（只用於分割與指標計算）。`hw02/requirements.txt` 明列實際使用版本。

    **Environment**: Python 3.9+, PyTorch, NumPy, Matplotlib, and scikit-learn (only for the split and metric computation). `hw02/requirements.txt` lists the versions actually used.

- **運算資源**：$28\times28$ 灰階影像很小，兩個模型在一般筆電 CPU 上幾分鐘內即可訓練完成；可使用免費的 Google Colab／Kaggle Notebook GPU，但不得要求付費服務。報告記錄使用的硬體與每個模型的訓練時間。

    **Compute**: $28\times28$ grayscale images are small, and both models train in a few minutes on an ordinary laptop CPU; the free Google Colab / Kaggle Notebook GPU may be used, but no paid service may be required. The report records the hardware used and the training time of each model.

- **隨機性**：資料分割種子固定為 42；模型初始化與 mini-batch 打亂使用可重現的種子並註明。

    **Randomness**: the data split seed is fixed at 42; model initialization and mini-batch shuffling use reproducible seeds, which you state.

## 操作指引（Workflow）

1. 在個人 Private Repo（[課程作業範本](https://github.com/ndhuccc/idl-2026-hw-template)）建立 `hw02/`，保留 `report.md`、`code/`、`figures/`。

    Create `hw02/` in your personal Private Repo ([course assignment template](https://github.com/ndhuccc/idl-2026-hw-template)), keeping `report.md`, `code/` and `figures/`.

2. 註冊／登入 Kaggle，用課程提供的邀請連結（見 LabTube 作業說明或課堂／e 學苑公告）加入競賽並同意規則；**立刻到 [https://www.kaggle.com/competitions/idl115-hgr-2026/team](https://www.kaggle.com/competitions/idl115-hgr-2026/team) 把 Team Name 改成學號**；再到 [https://www.kaggle.com/competitions/idl115-hgr-2026/data](https://www.kaggle.com/competitions/idl115-hgr-2026/data) 按 **Download All** 下載資料到 `hw02/data/`（不要 commit）。

    Sign up / log in to Kaggle, join the competition with the invitation link provided by the course (see the LabTube assignment page or the class / e-learning announcement) and accept the rules; **immediately change the Team Name to your student ID at [https://www.kaggle.com/competitions/idl115-hgr-2026/team](https://www.kaggle.com/competitions/idl115-hgr-2026/team)**; then go to [https://www.kaggle.com/competitions/idl115-hgr-2026/data](https://www.kaggle.com/competitions/idl115-hgr-2026/data), click **Download All**, and save the data to `hw02/data/` (do not commit it).

3. 先完成第 1 題的架構設計與逐層計算，再寫 `models.py`，印出實際參數數核對。

    Finish the architecture design and layer-by-layer calculation of Task 1 first, then write `models.py` and print the actual parameter counts to check.

4. 寫 `data.py` 完成分割與前處理，產生 `samples.png`。

    Write `data.py` to do the split and preprocessing, and produce `samples.png`.

5. 用 `train.py` 訓練兩個模型（各 3 個種子），保存最佳權重與曲線。

    Train both models with `train.py` (3 seeds each), saving the best weights and the curves.

6. 執行 `robustness.py` 完成參數對照與平移測試。

    Run `robustness.py` for the parameter-matched comparison and the shift test.

7. 產生 `submission.csv` 並提交 Kaggle，截圖放入 `figures/`；完成錯誤分析與「AI 使用聲明與引用」。

    Produce `submission.csv` and submit it to Kaggle, put the screenshot in `figures/`; finish the error analysis and the "AI usage statement and citations".

8. 在個人 Repo 根目錄執行 `python tools/check_structure.py hw02`，排除 FAIL；以多次有意義的 commit 紀錄進度。

    Run `python tools/check_structure.py hw02` at the root of your personal repo and clear all FAILs; record your progress with many meaningful commits.

9. 截止前執行 `git tag hw02-submit`、`git push origin hw02-submit`；到 LabTube 登記作業並上傳執行結果圖，不上傳程式碼。

    Before the deadline, run `git tag hw02-submit` and `git push origin hw02-submit`; register the assignment on LabTube and upload the result figures (do not upload code).

10. 截止後依課程公告參加理解測驗。

    After the deadline, take the comprehension quiz according to the course announcement.

## 繳交內容（Deliverables）

- `hw02/report.md`：§1 摘要；§2 架構、輸出尺寸與參數計算；§3 資料分割、訓練結果、表格與圖；§4 公平比較、平移測試、Kaggle 結果與錯誤分析；末尾「AI 使用聲明與引用」。

    `hw02/report.md`: §1 summary; §2 architecture, output shapes and parameter counts; §3 data split, training results, tables and figures; §4 fair comparison, shift test, Kaggle result and error analysis; at the end, the "AI usage statement and citations".

- `hw02/code/data.py`、`models.py`、`train.py`、`robustness.py`、`predict.py`（產生 `submission.csv`），及 `hw02/code/README.md`。

    `hw02/code/data.py`, `models.py`, `train.py`, `robustness.py`, `predict.py` (produces `submission.csv`), and `hw02/code/README.md`.

- `hw02/requirements.txt`、`.gitignore`（排除資料與大型權重檔）。

    `hw02/requirements.txt` and `.gitignore` (excluding data and large weight files).

- `hw02/figures/` 下五張指定圖：`samples.png`、`loss_curves.png`、`confusion_matrices.png`、`shift_robustness.png`、`misclassified.png`，以及 Kaggle 提交截圖（允許多面板圖）。

    Under `hw02/figures/`: the five required figures `samples.png`, `loss_curves.png`, `confusion_matrices.png`, `shift_robustness.png`, `misclassified.png`, plus the Kaggle submission screenshot (multi-panel figures are allowed).

- 執行結果圖另依 LabTube 規範上傳；**程式碼只存放 Private Repo**。

    The result figures are uploaded separately as LabTube requires; **code is stored only in the Private Repo**.

## 評分標準（Rubric）

本作業的三個面向與點數為準確率 40、實驗與圖表 35、重現性 25（本作業以「準確率」取代一般作業的「推導正確性」）。下表「優／可／待加強」的分數是參考點，可給 0 到該面向滿分的任何整數；作品落在兩個等級描述之間時，給介於這兩個參考點之間的整數。AI 評分與教師複核只閱讀繳交的程式碼、報告、圖表、檔案與 git 提交紀錄（commit log），不執行學生程式。重現性只看標籤 `hw02-submit` 指向的版本，以及該版本之前有改到 `hw02/` 的 commit。提交紀錄要求同 [作業總說明](../README.md) §4.3；有 AI 協助的 commit 須依 [課綱的生成式 AI 使用政策](../../syllabus.md) 記錄四欄。

This assignment has three criteria and points: accuracy 40, experiments and figures 35, reproducibility 25 (this assignment uses "accuracy" in place of the usual "correctness of analysis"). The scores for Excellent / Adequate / Needs work in the table are reference points; you may give any integer from 0 to the criterion's maximum, and work between two level descriptions gets an integer between the two reference points. AI grading and teacher review read only the submitted code, report, figures, files and git commit log; student programs are not run. Reproducibility looks only at the version the `hw02-submit` tag points to and the commits before it that changed `hw02/`. The commit-history requirements are the same as §4.3 of the [assignment guide](../README.md); commits made with AI help must record the four fields according to the [syllabus's generative AI policy](../../syllabus.md).

| 面向(配分) | 優 Excellent | 可 Adequate | 待加強 Needs work |
|---|---|---|---|
| 實驗與圖表(35) | **35**：兩個模型在相同分割與預算下完成多種子訓練，五張指定圖、參數對照 MLP、平移測試、Kaggle 結果（或說明）與錯誤分析齊全，標示清楚且討論引用具體數據<br>35: both models trained over multiple seeds under the same split and budget; the five required figures, the parameter-matched MLP, the shift test, the Kaggle result (or an explanation) and error analysis are all present, clearly labeled, and the discussion cites concrete data | **25**：主要訓練結果、表格和圖存在，但少一項輔助比較（如參數對照、平移測試或多種子）、必要標示，或部分解釋未連結數據<br>25: main training results, tables and figures exist, but one supporting comparison (parameter-matched MLP, shift test or multiple seeds) or a required label is missing, or some explanations are not tied to data | **10**：主要實驗或重要圖表顯著缺漏、比較條件不公平，或解釋與數據明顯矛盾<br>10: main experiments or important figures are largely missing, the comparison is unfair, or explanations clearly contradict the data |

表中的面向為實驗與圖表 (experiments and figures，35 分)，評分時一併檢視第 1 題的逐層形狀與參數數是否完整且與程式一致、參數共享、稀疏連接與感受野的說明是否正確；「準確率」(accuracy，40 分) 與「重現性」(reproducibility，25 分) 見下方。

The criterion in the table is 實驗與圖表 (experiments and figures, 35 points); it also covers whether Task 1's layer-by-layer shapes and parameter counts are complete and consistent with the program, and whether parameter sharing, sparse connectivity and the receptive field are explained correctly. The criteria 準確率 (accuracy, 40 points) and 重現性 (reproducibility, 25 points) are described below.

### 準確率（40，分級計分）（Accuracy: 40 points, banded scoring）

依你在 Kaggle 排行榜上的準確率（百分制）分五級給分：

Your score is determined by your accuracy (in percent) on the Kaggle leaderboard, in five bands:

| 準確率 Accuracy | 得分 Points |
|---|---|
| (90, 100] | **40** |
| (80, 90] | **32** |
| (70, 80] | **24** |
| (60, 70] | **16** |
| [0, 60] | **8** |

- 截止前以 Public score 暫評；Private score 公布後，以 Private score 為準重新核算。

    Before the deadline the Public score is used for provisional grading; once the Private score is published, the score is recalculated with the Private score.

- 隊名須為學號，並在報告與 LabTube 附上提交截圖（要看得到隊名與 score）；完全沒有提交 Kaggle 結果，此面向為 0。

    The team name must be your student ID, and the submission screenshot (team name and score visible) must be attached in the report and on LabTube; with no Kaggle submission at all, this criterion scores 0.

### 重現性（25，比例計分）（Reproducibility: 25 points, proportional scoring）

重現性分數 = 四捨五入( (環境與追溯 + 提交紀錄 + AI commit 四欄) ÷ 3 × 25 )，小數部分剛好 0.5 時進位。

Reproducibility score = round( (Environment & traceability + Commit history + AI commit fields) ÷ 3 × 25 ); a fractional part of exactly 0.5 rounds up.

**環境與追溯**（優 = 1，差一點 = 0.5，不足 = 0）

**Environment and traceability** (excellent = 1, close = 0.5, insufficient = 0)

- **優（1）**：`code/README.md` 提供資料下載與放置方式、執行指令、分割、種子、版本及輸出路徑；`requirements.txt`、圖表、報告和程式設定一致，可由靜態檢視追溯結果。

    **Excellent (1)**: `code/README.md` gives how to download and place the data, run commands, the split, seeds, versions and output paths; `requirements.txt`, figures, report and code settings agree, so the results can be traced by static inspection.

- **差一點（0.5）**：主要檔案齊備且設定可追溯，但版本、種子、分割說明、資料取得方式、執行指令或報告一致性缺少其中一項。

    **Close (0.5)**: the main files are complete and the settings traceable, but one of these is missing: versions, seeds, split description, how to obtain the data, run commands, or consistency with the report.

- **不足（0）**：缺少關鍵程式或執行說明，無法判斷實驗如何產生。

    **Insufficient (0)**: key code or run instructions are missing, so it is impossible to tell how the experiments were produced.

**提交紀錄**（優 = 1，差一點 = 0.5，不足 = 0）

**Commit history** (excellent = 1, close = 0.5, insufficient = 0)

- **優（1）**：有改到 `hw02/` 的 commit 為多次、有意義的逐步提交，訊息看得出改了什麼。

    **Excellent (1)**: the commits that changed `hw02/` are many meaningful step-by-step commits whose messages show what changed.

- **差一點（0.5）**：commit 多於一次，但訊息多半空泛，或仍有一次 commit 放入絕大部分成品。

    **Close (0.5)**: more than one commit, but the messages are mostly vague, or one commit still contains most of the finished work.

- **不足（0）**：實質上只有一次大量 commit，或無法看出開發過程。

    **Insufficient (0)**: effectively a single bulk commit, or the development process cannot be seen.

**AI commit 四欄**（完成比例，0–1）

**The four AI-commit fields** (completion ratio, 0–1)

此項 =（四欄 `AI-Tool`、`AI-Prompt`、`AI-Reason`、`Human-Judgment` 都寫齊且對應該次修改的有 AI 協助 commit 數）÷（有 AI 協助的 commit 數）。報告寫「本作業未使用生成式 AI」且 commit 訊息也未顯示使用 AI 時，此項 = 1。報告或 commit 訊息顯示有使用 AI，但沒有任何 commit 寫了這四欄，此項 = 0。報告聲明與 commit 訊息互相矛盾時，視同有 AI 協助卻未依格式記錄。

This item = (number of AI-assisted commits whose four fields `AI-Tool`, `AI-Prompt`, `AI-Reason`, `Human-Judgment` are all filled in and match that change) ÷ (number of AI-assisted commits). If the report says "this assignment did not use generative AI" and the commit messages also show no AI use, this item = 1. If the report or commit messages show AI use but no commit has the four fields, this item = 0. If the report statement and the commit messages contradict each other, it counts as AI help without the required record.

作業 Rubric 分數 = 三個面向得分合計（滿分 100）；完全沒有繳交該面向的內容則該面向為 0。另依 [課程作業總說明](../README.md) §6.1，以作業理解測驗得分率調整最終作業分數。遲交依課綱規範處理。

Assignment Rubric score = sum of the three criteria (maximum 100); a criterion with no submitted content scores 0. The final assignment score is further adjusted by the comprehension-quiz score rate according to §6.1 of the [assignment guide](../README.md). Late submissions follow the syllabus rules.

## 常見錯誤（Common mistakes）

- Kaggle 的 Team Name 沒改成學號，排行榜上認不出是誰，該次提交不予計分。

    The Kaggle Team Name was not changed to the student ID, so the leaderboard cannot tell who you are, and that submission is not scored.

- MLP 與 CNN 使用不同的影像尺寸、正規化或資料分割，導致比較不公平。

    The MLP and the CNN use different image sizes, normalization or data splits, so the comparison is unfair.

- 卷積輸出尺寸忘了 padding／stride，或參數數漏算 bias；表格數字與程式印出的不一致。

    Forgetting padding/stride in the convolution output size, or forgetting the bias in the parameter count; table numbers that disagree with the program output.

- 用自留測試集或 Kaggle 分數挑選學習率、epoch 或架構。

    Choosing the learning rate, epoch or architecture with the held-out test set or the Kaggle score.

- 只訓練一次就下結論，沒有多種子的平均與標準差。

    Drawing conclusions from a single training run, with no mean and standard deviation over seeds.

- 把 CNN 較好的結果直接歸因於「卷積」，忽略參數量與訓練預算的差異；或不看數據就斷定 CNN 一定贏。

    Attributing the CNN's better result directly to "convolution" while ignoring differences in parameter count and training budget; or declaring that the CNN must win without looking at the data.

- 準確率都接近 99% 時只比 accuracy 而不看混淆矩陣與錯誤樣本；平移測試時讓影像換行繞回（wrap-around）而不是補 0，或平移後又重新訓練。

    When accuracies are all near 99%, comparing accuracy only without the confusion matrix and misclassified samples; in the shift test, letting the image wrap around instead of padding with 0, or retraining after shifting.

- 把 Kaggle 原始資料或大型權重檔 commit 到 Repo。

    Committing the raw Kaggle data or large weight files to the repo.

- 混淆矩陣兩個模型用不同色階，卻直接並排比較。

    Using different color scales for the two models' confusion matrices but placing them side by side as if comparable.

- 只用一次大量 commit 交入全部 `hw02/`，或有 AI 協助的 commit 沒有寫齊四欄。

    Handing in all of `hw02/` in one bulk commit, or AI-assisted commits without all four fields.

## 生成式 AI 使用聲明（Generative AI use statement）

本課程允許使用 AI 工具，但學生必須能解釋並檢驗所有使用的程式；`report.md` 末尾請以「AI 使用聲明與引用」列明工具／來源、目的、驗證方式。沒有使用 AI 亦要明寫「本作業未使用生成式 AI」。如某次 commit 使用 AI，依 [課綱政策](../../syllabus.md) 於提交訊息記錄 `AI-Tool`、`AI-Prompt`、`AI-Reason`、`Human-Judgment` 四欄，並保留多次有意義的 commit。參考 Kaggle 公開 Notebook 時，也必須在聲明中列出連結並說明你改了什麼。

This course allows AI tools, but students must be able to explain and verify all the code they use. At the end of `report.md`, list the tool/source, purpose and verification method under "AI usage statement and citations". If you used no AI, write "this assignment did not use generative AI". When a commit used AI, record the four fields `AI-Tool`, `AI-Prompt`, `AI-Reason` and `Human-Judgment` in the commit message according to the [syllabus policy](../../syllabus.md), and keep many meaningful commits. If you refer to a public Kaggle notebook, list its link in the statement and explain what you changed.
