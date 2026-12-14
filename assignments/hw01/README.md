# HW 01 — Backpropagation：兩層與三層 MLP 的函數逼近與雙螺旋分類

> HW 01 — Backpropagation: function approximation with two- and three-layer MLPs and double-spiral classification

| 項目 Item | 內容 Content |
|---|---|
| 發佈日 | 2026-10-19 |
| 截止日 | 2026-11-16（23:59，台北時間）(23:59, Taipei time) |
| 繳交方式 | 個人 Private Repo `idl-2026-hw-<學號>` 的 `hw01/`，邀請 `ndhuccc` 為協作者，截止前推送 `hw01-submit` 標籤；詳見 [作業總說明](../README.md)，並於 LabTube 登記 Repo、上傳結果圖<br>Submission: the `hw01/` folder of your personal private repo `idl-2026-hw-<student ID>`; invite `ndhuccc` as a collaborator and push the `hw01-submit` tag before the deadline; see the [assignment guide](../README.md), then register the repo and upload the result figures on LabTube |
| 配分 | 100 |
| 對應單元 | 反向傳播與梯度下降 Backpropagation & Gradient Descent |
| 預計花費 | 約 8–12 小時（建議）(about 8–12 hours, suggested) |

表中第一欄的項目依序為：發佈日 (release date)、截止日 (due date)、繳交方式 (submission)、配分 (points)、對應單元 (course unit)、預計花費 (estimated time)。

The labels in the first column are, in order: 發佈日 (release date), 截止日 (due date), 繳交方式 (submission), 配分 (points), 對應單元 (course unit), and 預計花費 (estimated time).

## 學習目標（Learning objectives）

> 2026-11-05 更新：截止時間延後一週至 2026-11-16 23:59。
>
> Updated 2026-11-05: the deadline was postponed by one week to 2026-11-16 23:59.

完成後你能：

After finishing, you can:

1. 說明 MLP 的前向傳播、鏈鎖律與反向傳播，並自行推導矩陣梯度（對應 [MLP](../../lectures/lec02-kp05-mlp-and-nonlinearity.md) 與 [反向傳播](../../lectures/lec03-kp06-backpropagation.md)）。

    Explain forward propagation, the chain rule and backpropagation of an MLP, and derive the matrix gradients yourself (see [MLP](../../lectures/lec02-kp05-mlp-and-nonlinearity.md) and [backpropagation](../../lectures/lec03-kp06-backpropagation.md)).

2. 以 NumPy 實作可設定一個或兩個隱藏層的 MLP，不依賴自動微分；以有限差分檢驗梯度。

    Implement, with NumPy, an MLP with one or two hidden layers without relying on automatic differentiation, and check its gradients with finite differences.

3. 對兩變數非線性回歸與二維雙螺旋分類進行可重現實驗，比較兩層、三層網路的訓練結果（對應 [損失函數](../../lectures/lec02-kp07-loss-functions.md) 與 [mini-batch](../../lectures/lec03-kp08-mini-batch-and-epoch.md)）。

    Run reproducible experiments on two-variable nonlinear regression and two-dimensional double-spiral classification, and compare the results of two-layer and three-layer networks (see [loss functions](../../lectures/lec02-kp07-loss-functions.md) and [mini-batch](../../lectures/lec03-kp08-mini-batch-and-epoch.md)).

4. 以圖表與數據分析模型容量、超參數與泛化表現，說明自己的設計選擇。

    Analyze model capacity, hyperparameters and generalization with figures and numbers, and justify your own design choices.

## 背景與先備知識（Background and prerequisites）

本作業約定「層」只計算含可訓練權重的層；兩層 MLP 指 **1 個隱藏層 + 1 個輸出層**，三層 MLP 指 **2 個隱藏層 + 1 個輸出層**，輸入層不計入。

In this assignment a "layer" counts only layers with trainable weights: a two-layer MLP means **1 hidden layer + 1 output layer**, a three-layer MLP means **2 hidden layers + 1 output layer**, and the input layer is not counted.

對第 $l$ 層，前向傳播可寫成 $Z^{(l)}=A^{(l-1)}W^{(l)}+b^{(l)}$；隱藏層 $A^{(l)}=\tanh(Z^{(l)})$。每列是一筆樣本，$A^{(0)}=X$。反向傳播使用鏈鎖律計算損失對 $W^{(l)},b^{(l)}$ 的偏導數，然後以 mini-batch 梯度下降更新參數。

For layer $l$, forward propagation is written $Z^{(l)}=A^{(l-1)}W^{(l)}+b^{(l)}$, and a hidden layer has $A^{(l)}=\tanh(Z^{(l)})$. Each row is one sample and $A^{(0)}=X$. Backpropagation uses the chain rule to compute the partial derivatives of the loss with respect to $W^{(l)},b^{(l)}$, and the parameters are then updated by mini-batch gradient descent.

回歸使用線性輸出與 $L_{\mathrm{MSE}}=\frac{1}{m}\sum_{i=1}^m (\hat y_i-y_i)^2$；分類使用 sigmoid 輸出與二元交叉熵 $L_{\mathrm{BCE}}=-\frac{1}{m}\sum_i[y_i\log\hat p_i+(1-y_i)\log(1-\hat p_i)]$。實作需注意對數的數值穩定性。

Regression uses a linear output with $L_{\mathrm{MSE}}=\frac{1}{m}\sum_{i=1}^m (\hat y_i-y_i)^2$; classification uses a sigmoid output with the binary cross-entropy $L_{\mathrm{BCE}}=-\frac{1}{m}\sum_i[y_i\log\hat p_i+(1-y_i)\log(1-\hat p_i)]$. Pay attention to the numerical stability of the logarithm in your implementation.

先備知識：矩陣乘法、偏微分、鏈鎖律、NumPy broadcasting、訓練／驗證／測試集的用途。

Prerequisites: matrix multiplication, partial derivatives, the chain rule, NumPy broadcasting, and the purposes of the training, validation and test sets.

## 題目（Tasks）

> **不按題目分配個別分數。** 第 1、2 題主要對應「推導正確性」；第 3、4 題及模型比較對應「實驗與圖表」；程式、設定、執行說明、提交紀錄與 AI commit 四欄對應「重現性」。統一依下方 Rubric 評分。
>
> **No separate points per task.** Tasks 1 and 2 mainly map to "correctness of derivation"; Tasks 3 and 4 and the model comparison map to "experiments and figures"; the code, settings, run instructions, commit history and the four AI-commit fields map to "reproducibility". Everything is graded by the single rubric below.

### 第 1 題：推導 Backpropagation（`report.md` §2）（Task 1: Derive backpropagation, `report.md` §2）

- **任務**：使用上述「樣本為列」記號，分別推導輸出層和至少一層隱藏層的誤差訊號、$\partial L/\partial W^{(l)}$、$\partial L/\partial b^{(l)}$；解釋為什麼三層網路要將誤差再向前一層傳回。說明 MSE 線性輸出與 BCE sigmoid 輸出的不同。

    **Task**: Using the "samples as rows" notation above, derive the error signal, $\partial L/\partial W^{(l)}$ and $\partial L/\partial b^{(l)}$ for the output layer and for at least one hidden layer; explain why a three-layer network must pass the error back one more layer; and explain how the MSE with a linear output differs from the BCE with a sigmoid output.

- **輸入**：符號化的 $X\in\mathbb R^{m\times 2}$、標籤 $Y\in\mathbb R^{m\times 1}$、權重和偏置；不提供數值答案。

    **Input**: symbolic $X\in\mathbb R^{m\times 2}$, labels $Y\in\mathbb R^{m\times 1}$, weights and biases; no numerical answers are provided.

- **輸出**：報告 §2，含張量形狀表、逐步推導及 3–6 句文字解釋；不得只貼最終公式。

    **Output**: §2 of the report, with a table of tensor shapes, a step-by-step derivation and 3–6 sentences of explanation; do not paste only the final formulas.

- **限制**：不使用自動微分代替推導；公式以 Markdown/LaTeX 表示。

    **Constraints**: do not use automatic differentiation in place of the derivation; write formulas in Markdown/LaTeX.

### 第 2 題：實作通用 MLP 與梯度檢查（`code/mlp.py`、`code/gradient_check.py`）（Task 2: Implement a general MLP and gradient check）

- **任務**：用 NumPy 自行實作初始化、`forward`、`backward`、`update`、`predict`，支援設定 `hidden_sizes=[32]` 和 `hidden_sizes=[32,32]`，並以中央差分數值梯度對比分析梯度。

    **Task**: Implement initialization, `forward`, `backward`, `update` and `predict` yourself with NumPy, supporting `hidden_sizes=[32]` and `hidden_sizes=[32,32]`, and compare the analytic gradients with central-difference numerical gradients.

- **輸入介面**（可用類別或等價函式；在 `code/README.md` 說明）：`MLP(input_dim: int, hidden_sizes: list[int], output_dim: int, task: str, seed: int)`；`forward(X: ndarray) -> ndarray`、`backward(X: ndarray, y: ndarray) -> dict`、`predict(X: ndarray) -> ndarray`。 `X` 的形狀 `(m,2)`，`y` 和輸出 `(m,1)`；`task` 可為 `regression` 或 `classification`。

    **Input interface** (a class or equivalent functions are fine; describe it in `code/README.md`): `MLP(input_dim: int, hidden_sizes: list[int], output_dim: int, task: str, seed: int)`; `forward(X: ndarray) -> ndarray`, `backward(X: ndarray, y: ndarray) -> dict`, `predict(X: ndarray) -> ndarray`. `X` has shape `(m,2)`, `y` and the output have shape `(m,1)`; `task` is either `regression` or `classification`.

- **輸出**：梯度檢查表，列出至少每個權重層各 1 組梯度檢查的相對誤差、檢查的參數數量與有限差分步長（建議 $h=10^{-5}$）；說明若有不一致如何排查。以 `hw01/figures/gradient_check.png` 呈現可讀結果（例如各層最大相對誤差柱狀圖）。

    **Output**: a gradient-check table listing, for at least one check per weight layer, the relative error, the number of parameters checked and the finite-difference step size (suggested $h=10^{-5}$); explain how you would track down any mismatch. Present a readable result in `hw01/figures/gradient_check.png` (for example a bar chart of the maximum relative error of each layer).

- **限制**：核心 MLP 前向、反向、梯度更新不得使用 PyTorch/TensorFlow/JAX autograd、`torch.nn`、scikit-learn MLP 或現成訓練器；允許 NumPy、Matplotlib。可自行選擇穩定化方式並說明。

    **Constraints**: the core MLP forward pass, backward pass and gradient update must not use PyTorch/TensorFlow/JAX autograd, `torch.nn`, the scikit-learn MLP or an off-the-shelf trainer; NumPy and Matplotlib are allowed. You may choose and explain your own stabilization method.

### 第 3 題：雙變數非線性函數逼近（`code/train_regression.py`）（Task 3: Two-variable nonlinear function approximation）

- **任務**：以相同資料與分割，分別訓練兩層和三層 MLP，比較驗證集曲線和獨立測試集的 MSE。

    **Task**: Train a two-layer and a three-layer MLP on the same data and split, and compare the validation curves and the MSE on the independent test set.

- **輸入**：$x_1,x_2\in[-1,1]$，目標為下式；由學生自己撰寫程式生成資料，固定隨機種子 42、訓練／驗證／測試各 2000／500／500 筆，彼此獨立抽樣：

    **Input**: $x_1,x_2\in[-1,1]$ with the target given by the formula below; write your own code to generate the data with a fixed random seed of 42 and 2000/500/500 samples for training/validation/test, drawn independently of each other:

$$
\begin{aligned}
f(x_1,x_2)={}&0.45\sin(2.5\pi x_1)\cos(1.5\pi x_2)\\
&+0.25\sin(3\pi x_1x_2)\\
&+0.20e^{-8[(x_1-0.35)^2+(x_2+0.25)^2]}\\
&-0.20e^{-10[(x_1+0.40)^2+(x_2-0.35)^2]}\\
&+0.15(x_1^2-x_2^2).
\end{aligned}
$$

- **輸出**：`hw01/figures/regression_comparison.png`（真實曲面、兩模型預測曲面、誤差圖，使用相同座標軸與尺度）；`hw01/figures/loss_curves.png`（兩種任務、兩種深度的訓練／驗證 loss，需有圖例）；報告表格列出各模型的測試 MSE 與超參數；至少 4 句以圖表數字支持的分析。

    **Output**: `hw01/figures/regression_comparison.png` (the true surface, the predicted surfaces of both models and the error plots, all with the same axes and scale); `hw01/figures/loss_curves.png` (training/validation loss for both tasks and both depths, with a legend); a table in the report listing the test MSE and hyperparameters of each model; and at least 4 sentences of analysis supported by numbers from the figures.

- **限制**：使用 `tanh` 隱藏層、線性輸出、MSE；兩層 `2–32–1`，三層 `2–32–32–1`；只用訓練集更新權重、驗證集調參、測試集最後評估。訓練 Epoch、batch size、學習率由學生自行選擇並列於報告。

    **Constraints**: use `tanh` hidden layers, a linear output and MSE; two layers `2–32–1`, three layers `2–32–32–1`; update the weights only with the training set, tune on the validation set and evaluate on the test set only at the end. Choose the number of epochs, the batch size and the learning rate yourself and list them in the report.

### 第 4 題：雙螺旋二元分類（`code/train_spiral.py`）（Task 4: Double-spiral binary classification）

- **任務**：在相同資料分割下訓練兩層與三層 MLP，繪製決策邊界並分析錯誤分類區域。

    **Task**: Train a two-layer and a three-layer MLP on the same data split, plot the decision boundaries and analyze the misclassified regions.

- **輸入**：各類別以 $t\sim U(0,1)$ 生成，$r(t)=0.12+0.82t$、$\theta_k(t)=3\pi t+k\pi$、$k\in\{0,1\}$，

    **Input**: each class is generated with $t\sim U(0,1)$, $r(t)=0.12+0.82t$, $\theta_k(t)=3\pi t+k\pi$ and $k\in\{0,1\}$,

$$
(x_1,x_2)=(r\cos\theta_k,r\sin\theta_k)+(\epsilon_1,\epsilon_2),\qquad \epsilon_j\sim\mathcal N(0,0.035^2).
$$

固定隨機種子 42，各分割採均衡兩類且不共用樣本：訓練 2000、驗證 500、測試 500 筆。

Fix the random seed at 42; each split is balanced between the two classes and shares no samples: 2000 for training, 500 for validation and 500 for test.

- **輸出**：`hw01/figures/spiral_boundaries.png`（資料點及兩模型決策邊界，註明類別、座標軸與機率 0.5 的界線），並於 `report.md` 列出兩模型的測試 accuracy、confusion matrix、訓練／驗證 loss；至少 4 句有根據的觀察。

    **Output**: `hw01/figures/spiral_boundaries.png` (the data points and the decision boundaries of both models, labelling the classes, the axes and the probability-0.5 contour), and in `report.md` list the test accuracy, confusion matrix and training/validation loss of both models; at least 4 sentences of well-founded observations.

- **限制**：使用 `tanh` 隱藏層、sigmoid 輸出、BCE；兩層 `2–32–1`，三層 `2–32–32–1`，依驗證集選擇超參數，不以測試集調整。避免事先假定三層一定優於兩層。

    **Constraints**: use `tanh` hidden layers, a sigmoid output and BCE; two layers `2–32–1`, three layers `2–32–32–1`; choose hyperparameters on the validation set, never on the test set. Do not assume beforehand that three layers must beat two.

### 第 5 題：模型比較與反思（`report.md` §4）（Task 5: Model comparison and reflection）

- **任務**：比較兩個深度在兩個任務上的表現，討論「深度」和「參數總數」的混淆因素；自行選一個可控制的超參數（例如學習率或 mini-batch 大小），在其中一個任務進行兩種設定的比較。

    **Task**: Compare the two depths on the two tasks and discuss "depth" being confounded with "total number of parameters"; choose one controllable hyperparameter yourself (for example the learning rate or the mini-batch size) and compare two settings of it on one of the tasks.

- **輸入**：前四題的結果及學生自行選定的超參數對照設定。

    **Input**: the results of the first four tasks and the hyperparameter settings you chose to compare.

- **輸出**：報告一張四模型彙整表、至少一張有標示的超參數對照圖、6–10 句討論，指出觀察、證據及限制；列出各架構參數個數的計算方式。

    **Output**: in the report, one summary table of the four models, at least one labelled figure comparing the hyperparameter settings, and 6–10 sentences of discussion stating observations, evidence and limitations; also show how the number of parameters of each architecture is computed.

- **限制**：不以測試結果挑選最佳超參數；不要把模型差異直接歸因於深度，而忽略參數數量的不同。

    **Constraints**: do not pick the best hyperparameters by test results; do not attribute the difference between models directly to depth while ignoring the different numbers of parameters.

## 資料與環境（Data and environment）

- **資料來源／授權**：回歸函數及雙螺旋生成公式為本次課程自訂的合成資料規格，不依賴第三方資料集；請學生使用 NumPy 依公式自行生成，無須下載有版權的資料。

    **Data source / license**: the regression function and the double-spiral generating formulas are synthetic data specifications defined for this course and do not depend on any third-party dataset; generate the data yourself with NumPy from the formulas, with no copyrighted data to download.

- **環境**：CPU 即可；Python 3.9+、NumPy、Matplotlib。`hw01/requirements.txt` 明列實際使用版本，`hw01/code/README.md` 說明安裝及執行步驟。

    **Environment**: a CPU is enough; Python 3.9+, NumPy and Matplotlib. `hw01/requirements.txt` lists the versions actually used, and `hw01/code/README.md` explains the installation and run steps.

- **隨機性**：資料生成種子固定為 42；模型初始化與 mini-batch 打亂使用可重現的隨機種子並註明。報告說明訓練／驗證／測試如何分離。

    **Randomness**: the data-generation seed is fixed at 42; model initialization and mini-batch shuffling use reproducible random seeds that you state. The report explains how the training, validation and test sets are separated.

- **公平性**：禁止要求 GPU 或付費服務；可依本機 CPU 能力調整 Epoch 數，但必須記錄且使用共同的比較設定。

    **Fairness**: do not require a GPU or any paid service; you may adjust the number of epochs to the capability of your local CPU, but you must record it and use a common setting for all comparisons.

## 操作指引（Workflow）

1. 用 [課程作業範本](https://github.com/ndhuccc/idl-2026-hw-template) 建立個人 Private Repo，邀請 `ndhuccc`；在 `hw01/` 保留 `report.md`、`code/`、`figures/`。

    Create your personal private repo from the [course assignment template](https://github.com/ndhuccc/idl-2026-hw-template) and invite `ndhuccc`; keep `report.md`, `code/` and `figures/` in `hw01/`.

2. 在 `hw01/requirements.txt` 指定環境，在 `hw01/code/README.md` 寫明執行指令與輸出位置。

    Specify the environment in `hw01/requirements.txt`, and write the run commands and output locations in `hw01/code/README.md`.

3. 先完成第 1 題推導，再寫 `mlp.py`，執行自己的 `gradient_check.py` 並保存結果。

    Finish the derivation of Task 1 first, then write `mlp.py`, run your own `gradient_check.py` and save the results.

4. 寫 `generate_data.py`、兩個訓練腳本，使用一致的資料分割與評估方式。

    Write `generate_data.py` and the two training scripts, using a consistent data split and evaluation method.

5. 產生指定圖表，將檔案保存在 `hw01/figures/`，從 `report.md` 使用相對路徑引用。

    Produce the required figures, save them in `hw01/figures/`, and reference them from `report.md` with relative paths.

6. 完成實驗比較、超參數選擇理由、程式限制及「AI 使用聲明與引用」。

    Complete the experimental comparison, the reasons for your hyperparameter choices, the limitations of your code and the "AI use statement and citations" (「AI 使用聲明與引用」).

7. 在個人 Repo 根目錄執行 `python tools/check_structure.py hw01`，排除 FAIL；以多次有意義的 commit 紀錄進度。

    Run `python tools/check_structure.py hw01` in the root of your personal repo and fix every FAIL; record your progress with several meaningful commits.

8. **作業正式發布後**，在截止前執行 `git tag hw01-submit`、`git push origin hw01-submit`；到 LabTube 登記 Repo 與作業，並上傳執行結果圖，不上傳程式碼。

    **After the assignment is officially released**, run `git tag hw01-submit` and `git push origin hw01-submit` before the deadline; register the repo and the assignment on LabTube and upload the result figures, but do not upload the code.

9. 截止後依課程公告參加理解測驗。**本次 HW01 的理解測驗改為選擇題**（2026-11-25 更正）：共 10 題單選、每題 4 個選項、限時約 10 分鐘；每題附上你自己 `hw01-submit` 版本程式的一小段，答對 1 分、答錯或未作答 0 分，由系統自動評分。

    After the deadline, take the comprehension quiz as announced in class. **The HW01 comprehension quiz is multiple choice** (corrected on 2026-11-25): 10 single-answer questions with 4 options each and a time limit of about 10 minutes; each question shows a short excerpt of your own `hw01-submit` code, a correct answer earns 1 point and a wrong or missing answer earns 0, and the system grades it automatically.

## 繳交內容（Deliverables）

- `hw01/report.md`：§1 摘要；§2 Backpropagation 推導及梯度檢查；§3 回歸／分類結果、表格、圖；§4 深度與超參數比較；末尾「AI 使用聲明與引用」。

    `hw01/report.md`: §1 summary; §2 backpropagation derivation and gradient check; §3 regression/classification results, tables and figures; §4 comparison of depth and hyperparameters; and the "AI use statement and citations" at the end.

- `hw01/code/mlp.py`、`gradient_check.py`、`generate_data.py`、`train_regression.py`、`train_spiral.py`，及 `hw01/code/README.md`。

    `hw01/code/mlp.py`, `gradient_check.py`, `generate_data.py`, `train_regression.py`, `train_spiral.py`, and `hw01/code/README.md`.

- `hw01/requirements.txt` 和 `hw01/figures/` 下四張指定圖（允許為多面板圖）。

    `hw01/requirements.txt` and the four required figures under `hw01/figures/` (multi-panel figures are allowed).

- 執行結果圖另依 LabTube 規範上傳；**程式碼只存放 Private Repo**。

    Upload the result figures separately according to the LabTube rules; **the code stays only in the private repo**.

## 評分標準（Rubric）

本課程每份作業一律使用固定的三個面向與點數（40／35／25），不得依題目自行改配分。下表「優／可／待加強」的分數是參考點。推導正確性可給 0–40 的任何整數，實驗與圖表可給 0–35 的任何整數（例如作品介於優與可之間可給 30），重現性可給 0–25 的任何整數，且仍依下方公式計算。作品落在兩個等級描述之間時，給介於這兩個參考點之間的整數。重現性滿分仍是 25，改為三項 0–1 的平均再乘 25，四捨五入成 0–25 的整數。AI 評分與教師複核只閱讀繳交的程式碼、報告、圖表、檔案與 git 提交紀錄（commit log），不執行學生程式。重現性只看標籤 `hw01-submit` 指向的版本，以及該版本之前有改到 `hw01/` 的 commit；用範本建立 Repo 時帶來、尚未改到 `hw01/` 的初始 commit 不算作業過程。提交紀錄的要求同 [作業總說明](../README.md) §4.3；有 AI 協助的 commit 須依 [課綱的生成式 AI 使用政策](../../syllabus.md) 記錄四欄。評分時對照 `report.md` 的「AI 使用聲明與引用」與 commit 訊息：兩者互相矛盾（例如聲明未使用生成式 AI，訊息卻出現 AI 工具）時，視同有 AI 協助卻未依格式記錄。

Every assignment in this course uses the same three criteria with fixed points (40/35/25); the points may not be changed per task. The scores for "excellent / adequate / needs work" in the table below are reference points. Correctness of derivation may receive any integer from 0 to 40, experiments and figures any integer from 0 to 35 (for example 30 for work between excellent and adequate), and reproducibility any integer from 0 to 25, still computed by the formula below. When a piece of work falls between two level descriptions, give an integer between the two reference points. The full score of reproducibility is still 25: it is the average of three scores in 0–1 multiplied by 25 and rounded to an integer from 0 to 25. AI grading and the instructor's review read only the submitted code, report, figures, files and git commit log, and do not run student programs. Reproducibility looks only at the version the tag `hw01-submit` points to and the commits before it that changed `hw01/`; initial commits that came with the template and did not change `hw01/` do not count as part of the work. The requirements for the commit history are the same as §4.3 of the [assignment guide](../README.md); commits made with AI assistance must record four fields according to the [syllabus policy on generative AI use](../../syllabus.md). When grading, the "AI use statement and citations" in `report.md` is compared with the commit messages: if they contradict each other (for example the statement says no generative AI was used but a commit message shows an AI tool), it is treated as AI assistance that was not recorded in the required format.

| 面向(配分) | 優 Excellent | 可 Adequate | 待加強 Needs work |
|---|---|---|---|
| 推導正確性(40) | **40**：§2 有完整鏈鎖律、各層的梯度式與形狀說明，`mlp.py` 的前後向傳播和推導一致，梯度檢查有逐層數字與解釋<br>Correctness of derivation: §2 has the complete chain rule, the gradient formulas and shapes of every layer, the forward and backward passes in `mlp.py` agree with the derivation, and the gradient check has per-layer numbers and an explanation | **28**：主要梯度公式、程式邏輯正確，但少一項完整推導、張量形狀、梯度檢查或解釋<br>The main gradient formulas and program logic are correct, but one of the full derivation, tensor shapes, gradient check or explanation is missing | **10**：核心反向傳播公式或程式梯度存在明顯關鍵錯誤，或僅呈現現成自動微分呼叫而無自行推導<br>The core backpropagation formulas or the program gradients contain clear critical errors, or only off-the-shelf automatic-differentiation calls are shown without your own derivation |
| 實驗與圖表(35) | **35**：兩個任務各有兩層／三層結果、指定曲面與決策邊界及 loss 圖、數值比較表與超參數對照，標示清楚且討論引用具體數據<br>Experiments and figures: both tasks have two-layer and three-layer results, the required surfaces, decision boundaries and loss plots, numerical comparison tables and a hyperparameter comparison, all clearly labelled, and the discussion cites concrete numbers | **25**：主要四組實驗、表格和圖存在，但少一項輔助比較、必要標示或有部分解釋未連結數據<br>The four main experiments, tables and figures exist, but one supporting comparison or required label is missing, or some explanations are not tied to the data | **10**：主要實驗或重要圖表顯著缺漏，或解釋與已呈現數據明顯矛盾<br>Main experiments or important figures are largely missing, or the explanations clearly contradict the data shown |

表中的面向名稱依序為：推導正確性 (correctness of derivation，40 分)、實驗與圖表 (experiments and figures，35 分)；第三個面向「重現性」(reproducibility，25 分) 在下方說明。

The criteria in the table are, in order: 推導正確性 (correctness of derivation, 40 points) and 實驗與圖表 (experiments and figures, 35 points); the third criterion, 重現性 (reproducibility, 25 points), is described below.

### 重現性（25，比例計分）（Reproducibility: 25 points, proportional scoring）

三項各給 0 到 1。重現性分數 = 四捨五入( (環境與追溯 + 提交紀錄 + AI commit 四欄) ÷ 3 × 25 )。四捨五入到最接近的整數；小數部分剛好是 0.5 時進位。結果是 0–25 的任何整數。

Each of the three items gets a score from 0 to 1. Reproducibility score = round( (environment and traceability + commit history + the four AI-commit fields) ÷ 3 × 25 ). Round to the nearest integer; a fractional part of exactly 0.5 rounds up. The result is any integer from 0 to 25.

**環境與追溯**（優 = 1，差一點 = 0.5，不足 = 0）

**Environment and traceability** (excellent = 1, almost = 0.5, insufficient = 0)

- **優（1）**：程式與輸入輸出結構吻合，`code/README.md` 提供指令、分割、種子、版本及輸出路徑；`requirements.txt`、圖表、報告和程式設定一致，可由靜態檢視追溯結果。

    **Excellent (1)**: the code matches the input/output structure, `code/README.md` gives the commands, split, seeds, versions and output paths; `requirements.txt`, the figures, the report and the program settings agree, so the results can be traced by static inspection.

- **差一點（0.5）**：主要檔案齊備且設定可追溯，但版本、種子、分割說明、執行指令或報告一致性缺少其中一項。

    **Almost (0.5)**: the main files are complete and the settings are traceable, but one of the versions, seeds, split description, run commands or report consistency is missing.

- **不足（0）**：缺少關鍵程式或執行說明，無法依提交內容判斷實驗如何產生。

    **Insufficient (0)**: key code or run instructions are missing, so it is impossible to tell from the submission how the experiments were produced.

**提交紀錄**（優 = 1，差一點 = 0.5，不足 = 0）

**Commit history** (excellent = 1, almost = 0.5, insufficient = 0)

- **優（1）**：有改到 `hw01/` 的 commit 為多次、有意義的逐步提交，各次訊息看得出改了什麼（例如推導、實作、實驗分次提交），沒有單一次大量 commit 把作業一次放入。

    **Excellent (1)**: the commits that changed `hw01/` are many meaningful, step-by-step commits whose messages show what changed (for example derivation, implementation and experiments committed separately), with no single large commit that adds the whole assignment at once.

- **差一點（0.5）**：commit 多於一次，但訊息多半空泛、看不出各次改了什麼，或仍有一次 commit 放入 `hw01/` 的絕大部分成品（其餘只是骨架、微調或補檔）。

    **Almost (0.5)**: there is more than one commit, but most messages are vague and do not show what changed, or one commit still adds most of the finished work of `hw01/` (the rest being only a skeleton, small tweaks or added files).

- **不足（0）**：實質上只有一次大量 commit，或無法看出開發過程。

    **Insufficient (0)**: essentially only one large commit, or the development process cannot be seen.

**AI commit 四欄**（完成比例，0–1）

**The four AI-commit fields** (completion ratio, 0–1)

此項 =（四欄 `AI-Tool`、`AI-Prompt`、`AI-Reason`、`Human-Judgment` 都寫齊，且內容對應該次修改的有 AI 協助 commit 數）÷（有 AI 協助的 commit 數）。報告已寫「本作業未使用生成式 AI」，而且 commit 訊息也未顯示使用 AI 時，此項 = 1。報告或 commit 訊息已顯示有使用 AI，但沒有任何 commit 能辨認為有 AI 協助，或沒有任何一則寫了這四欄，此項 = 0。

This item = (number of AI-assisted commits whose four fields `AI-Tool`, `AI-Prompt`, `AI-Reason` and `Human-Judgment` are all filled in and match that change) ÷ (number of AI-assisted commits). If the report says "本作業未使用生成式 AI" (this assignment used no generative AI) and no commit message shows AI use either, this item = 1. If the report or the commit messages show that AI was used but no commit can be identified as AI-assisted, or none of them wrote the four fields, this item = 0.

**例**：環境與追溯為優（1），提交紀錄為優（1），17 則有 AI 協助的 commit 裡 16 則四欄齊全且對得上該次修改。(1 + 1 + 16/17) ÷ 3 × 25 ≈ 24.5，四捨五入為 25。

**Example**: environment and traceability is excellent (1), commit history is excellent (1), and of 17 AI-assisted commits, 16 have all four fields and match the change. (1 + 1 + 16/17) ÷ 3 × 25 ≈ 24.5, which rounds to 25.

> **2026-10-29 更新。** 重現性（25 分）自即日起同時評提交紀錄與 AI commit 欄位：git 提交紀錄要是多次、有意義的逐步 commit，有 AI 協助的 commit 要在訊息中記錄 `AI-Tool`、`AI-Prompt`、`AI-Reason`、`Human-Judgment`。程式、設定與執行說明的原有要求仍然有效。三面向合計仍是 100。**2026-10-30 修訂：** 重現性改為三項得分的平均再乘 25（四捨五入成整數）。AI commit 四欄以完成比例計分（四欄齊全且對得上該次修改的 commit 數 ÷ 有 AI 協助的 commit 數）。此修訂取代同日較早的組合規則（一項不足給 18、兩項以上給 5）。**2026-11-03 修訂：** 三個面向的等級分數改為參考點，可給 0 到該面向滿分的任何整數；作品落在兩個等級描述之間時給中間的整數。重現性公式不變。
>
> **Update of 2026-10-29.** From now on, reproducibility (25 points) also grades the commit history and the AI-commit fields: the git history must consist of many meaningful, step-by-step commits, and commits made with AI assistance must record `AI-Tool`, `AI-Prompt`, `AI-Reason` and `Human-Judgment` in the message. The existing requirements on code, settings and run instructions still apply. The three criteria still total 100. **Revision of 2026-10-30:** reproducibility is now the average of the three item scores multiplied by 25 (rounded to an integer). The four AI-commit fields are scored as a completion ratio (number of commits with all four fields matching the change ÷ number of AI-assisted commits). This revision replaces the combination rule of earlier the same day (one insufficient item gives 18, two or more give 5). **Revision of 2026-11-03:** the level scores of the three criteria became reference points, and any integer from 0 to the full score of the criterion may be given; work between two level descriptions gets an integer in between. The reproducibility formula is unchanged.

作業 Rubric 分數 = 三個面向得分的合計(滿分 100)；完全沒有繳交該面向的內容則該面向為 0。推導正確性可給 0–40 的任何整數，實驗與圖表可給 0–35 的任何整數，重現性可給 0–25 的任何整數；等級分數是參考點，重現性仍依上方比例計算。另依 [課程作業總說明](../README.md) §6.1，以作業理解測驗得分率調整最終作業分數：`Rubric × (0.5 + 0.5 × 測驗答對題數 / 10)`（HW01 理解測驗為 10 題選擇題，2026-11-25 更正；原寫的「測驗得分 / 6」是 3 題簡答的算法）。遲交依課綱規範處理。

Assignment rubric score = the sum of the three criterion scores (full score 100); a criterion for which nothing was submitted gets 0. Correctness of derivation may receive any integer from 0 to 40, experiments and figures any integer from 0 to 35, and reproducibility any integer from 0 to 25; the level scores are reference points, and reproducibility is still computed by the proportional formula above. In addition, according to §6.1 of the [course assignment guide](../README.md), the final assignment score is adjusted by the score rate of the comprehension quiz: `Rubric × (0.5 + 0.5 × 測驗答對題數 / 10)`, where 測驗答對題數 is the number of quiz questions answered correctly (the HW01 comprehension quiz has 10 multiple-choice questions, corrected on 2026-11-25; the earlier "quiz score / 6" was the formula for 3 short-answer questions). Late submissions are handled according to the syllabus.

## 常見錯誤（Common mistakes）

- 把輸入層算進層數，導致兩層／三層架構定義不一致。

    Counting the input layer as a layer, so that the two-layer/three-layer architecture definitions become inconsistent.

- MSE 平均因子、BCE 與 sigmoid 的導數混用；權重維度或偏置 broadcasting 出錯。

    Mixing up the averaging factor of the MSE or the derivatives of BCE and sigmoid; wrong weight dimensions or wrong broadcasting of the bias.

- 用訓練集以外的資料更新權重，或依測試集成績挑選學習率。

    Updating the weights with data other than the training set, or choosing the learning rate by test-set results.

- loss 曲線、曲面圖或分類邊界缺座標軸／圖例，或不同模型使用不同色階卻直接比較。

    Loss curves, surface plots or classification boundaries without axes or a legend, or different models plotted with different color scales but compared directly.

- 梯度檢查只貼「pass」卻沒有逐層數值；未保存隨機種子、執行指令或套件版本。

    A gradient check that only shows "pass" without per-layer numbers; not saving the random seeds, the run commands or the package versions.

- 只用一次大量 commit 交入全部 `hw01/`，或有 AI 協助的 commit 沒有寫齊 `AI-Tool`、`AI-Prompt`、`AI-Reason`、`Human-Judgment`。

    Adding all of `hw01/` in one large commit, or AI-assisted commits that do not fill in all of `AI-Tool`, `AI-Prompt`, `AI-Reason` and `Human-Judgment`.

- 將三層模型較好的結果直接解讀為「只因為深度」，忽略參數總數不同。

    Interpreting a better three-layer result directly as "because of depth alone" while ignoring the different total numbers of parameters.

## 生成式 AI 使用聲明（Generative AI use statement）

本課程允許使用 AI 工具，但學生必須能解釋並檢驗所有使用的程式；`report.md` 末尾請以「AI 使用聲明與引用」列明工具／來源、目的、驗證方式。沒有使用 AI 亦要明寫「本作業未使用生成式 AI」。如某次 commit 使用 AI，依 [課綱政策](../../syllabus.md) 於提交訊息記錄 `AI-Tool`、`AI-Prompt`、`AI-Reason`、`Human-Judgment` 四欄，並保留多次有意義的 commit。

This course allows AI tools, but students must be able to explain and verify all the code they use; at the end of `report.md`, list the tool or source, the purpose and the way of verification under the heading 「AI 使用聲明與引用」 (AI use statement and citations). If you used no AI, you must still state clearly 「本作業未使用生成式 AI」 (this assignment used no generative AI). If a commit used AI, record the four fields `AI-Tool`, `AI-Prompt`, `AI-Reason` and `Human-Judgment` in the commit message according to the [syllabus policy](../../syllabus.md), and keep many meaningful commits.
