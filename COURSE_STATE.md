# 課程進度與決策紀錄(COURSE_STATE)

> **給 AI agent**:每次工作開始先讀本檔,結束前更新本檔。
> 勾選 `[x]` 表示完成;不要刪除舊紀錄,新紀錄加在「決策與異動紀錄」最上方。
> 此檔會被提交到 Git,**請勿寫入成績、學號、個資、密碼或 Token**。

## 基本資料

| 項目 | 內容 |
|---|---|
| 課程 | 深度學習導論(CSIE3544AA) |
| 學期 | 2026 秋季(東華 115/1,第 1 週起始 2026-09-07) |
| Repo | ndhuccc/idl-2026-fall |
| Repo 可見度 | Private(gh 確認) |
| 使用的 agent 工具 | Claude Code(桌面版) |
| agent 能力等級 | L2(gh 已登入,可建立 Repo 與修改設定) |

## 建立學期的檢查表(AGENTS.md §3)

- [x] Step 1 老師有 GitHub 帳號(ndhuccc)
- [x] Step 2 用範本建立學期 Repo(2-A 自動:gh repo create --template ndhuccc/course-template --private)
- [x] Step 3 agent 取得 Repo 存取(clone 到 C:\Users\ccchiang\Projects\idl-2026-fall)
- [x] Step 4 完成訪談,產生 `semester.toml`
- [x] Step 5 套用設定;網站建置無 ERROR;starter 19 失敗、solution 19 通過(Lab 03 因未裝 PyTorch skipped)
- [x] Step 6 提交並推送
- [x] Step 7a 啟用 Pages(Source: GitHub Actions),網址 https://ndhuccc.github.io/idl-2026-fall/
- [x] Step 7b 開啟 Discussions
- [x] Step 7c 手動觸發 `deploy-site` 並確認網站可開(run 38339534218 成功,網站回應 200)
- [ ] Step 8 初始化內容:週次(完成)、課綱評分與政策(完成)、範例 Lab 已刪除;HW 與講義內容待補(見待辦)
- [ ] Step 9 向老師總結

## 待辦事項

- [x] HW 01 正式作業已完成:`assignments/hw01/README.md`(「Backpropagation:兩層與三層 MLP 的函數逼近與雙螺旋分類」,發佈 2026-10-19、截止 2026-11-16 23:59；2026-11-05 由 2026-11-09 23:59 延後一週),`schedule.md`/`syllabus.md` 已同步;LabTube 匯入檔 `assignments/labtube-import/assignments_hw01.json` 已建立(`check_assignments.py` 0 FAIL / 0 WARN)。HW 02、HW 03 的週次未隨之改動。
- [x] HW 02 已同步 AA 班正式公告的題目及預定時程；作業細則以 e 學苑為準，其他班級不在此次同步範圍。
- [x] HW03 確切截止日與專題繳交說明已由 AA、AB 班正式公告（2027-01-03 23:59），網站來源文件同步；LabTube 實際開放／匯入另查。
- [x] 期末專題截止日與 LabTube 繳交規定依 AA、AB 班 12/25–26 e 學苑公告。專題 Repo 可見度及是否獨立未明訂。
- [ ] LabTube:在 LabTube 建課、匯入修課名單,並把「學生作業 Repo 名稱前綴」設為 `idl-2026`;向學生公告作業範本網址與 LabTube 網址
- [ ] 之後修改 `student-template/` 時,要手動同步到 `ndhuccc/idl-2026-hw-template`(學生已建立的 Repo 不會自動更新)
- [ ] 每週講義與投影片(第 1–3 週已完成:第 1 週 lec01 KP01–KP10、第 2 週 lec02 KP01–KP10、第 3 週 lec03 KP01–KP16;第 4 週 lec04 KP01–KP12(2026-10-21 由 18 個縮減);第 6 週 lec06 已完成 KP01、KP03、KP04(講義與中英文簡報),KP02(老師延後)、KP05–KP10 與全章地圖待補;其餘週次待補)
- [ ] 期中考範圍（第 9 週）
- [x] 期末第 17 週正式考試範圍已公告並同步至 `exams/scope-final.md`；考試時間、教室仍以班級通知為準。

## 決策與異動紀錄

- 2026-12-26 13:48（Asia/Taipei）— 教師明確同意同步 IDL 與 PR 網站；本 Repo 僅同步 IDL AA、AB 12/25–26 e 學苑公告。12/31 期末考：CNN、RNN、Attention Mechanism、Transformers，期中後至 12/24 授課內容為主，排除自主學習，講義為主、投影片輔助，一張 A4 小抄、無需計算機；不做現場發表。HW03 專題：各組有 UI 的深度學習展示系統，2027-01-03 23:59 截止，影片 10 分鐘內，PDF、GitHub、展示影片等交 LabTube，可使用外部資料與預訓練工具。更新 `README.md`、`schedule.md`、`syllabus.md`、`projects/README.md`、`exams/README.md`、`exams/scope-final.md`、`assignments/README.md`、`assignments/ai-agent-prompt.md`、`CHANGELOG.md`。保留原配分、HW02、個人作業 Private；HW03 Repo 可見度、獨立性與考場時間/地點未新增規則，LabTube 實際設定未動。來源：AA 46577/46583/46585，AB 46576/46584/46586（見專題與考試頁）。網站部署另以 Actions 及實際頁面確認。

- 2026-12-22 — 投影片下載頁在瀏覽器查詢 `ndhuccc/IDL115` 的正式 Player 發布，自動更新 Windows 免安裝版與安裝版，不需隨播放器改版重新部署。查詢失敗時，兩個入口皆指向公開 Player 發布清單；同步調整 `slides/FORMATS.md`。

- 2026-12-22 — 投影片下載頁與 `slides/FORMATS.md` 同步更新 JianBauDau Player 1.0.12 的 Windows 免安裝版與安裝版下載連結，來源為 `ndhuccc/IDL115` 的 `player-v1.0.12`。

- 2026-12-18 — 第 10–11 週 13 份英文版簡報上架：`slides/lec10-kp01`–`lec10-kp06`、`slides/lec11-kp01`–`lec11-kp07` 的 `-en.jbd.json`（中文版原檔已存在且逐檔 blob 相同，未變動）；`schedule.md` 第 10、11 週中文投影片連結後加上 ` · [English](slides/<stem>-en.jbd.json)`（自主學習單元兩連結皆加 `{ .self-study }`）；13 份 `lectures/lec10-*.md`、`lectures/lec11-*.md` 文首加入中英文投影片下載連結；`CHANGELOG.md` 已記錄。

- 2026-12-17 — 修正第 1 週教材來源、第 3 週已撤下的整章講義，以及第 1 週 KP06、KP09 的論文連結。

- 2026-12-17 — 更正第 10 週進度表，僅 KP06「影像與語音注意力」列為自主學習。講義標題、左側選單及投影片下載頁依進度表產生標示。

- 2026-12-17 — 依老師指定，為第 10 週 KP06、第 11 週 KP06–KP07、第 12 週 KP02–KP04 與 KP07、第 13 週 KP05–KP08、第 14 週 KP06–KP08加上雙語自主學習提示。課程網站依進度表標記產生講義主標題、側欄與投影片下載頁的藍紫色樣式。

- 2026-12-15 — 補上 HW 02 網站說明頁 `assignments/hw02/README.md`（內容取自 LabTube 課程 IDL115 已匯入的 hw02 `details_json`，連結改為相對路徑；表格「對應單元」＝LabTube 單元「卷積神經網路 Convolutional Neural Networks」）；`sync_nav.py` 更新側邊欄，`schedule.md` 開頭備註加入頁面連結，`CHANGELOG.md` 加一筆。未改 LabTube 資料庫、未建立 `assignments_hw02.json`；2026-12-15 公開頁不放 Kaggle 邀請連結（LabTube 說明內仍有），Rubric 面向名稱去掉英文以通過 check_assignments.py。尚未提交、推送，待老師同意。

- 2026-12-09 — 依 AA 班 e 學苑公告同步 HW 02：MLP vs. CNN 手勢影像辨識，LabTube 預定 12/10 08:00 開放、12/31 23:59 截止（臺灣時間）。只更新公開課綱、週表及異動紀錄；未變更 AB、LabTube、評分或期末專題。

- 2026-12-05（Asia/Taipei）— 依老師要求，投影片下載頁更新為 JianBauDau Player 1.0.11（`ndhuccc/IDL115` 的 `player-v1.0.11`，修正 1.0.10 的 Tab／Shift+Tab 換頁，同一畫面的多個步驟算一頁），同時提供免安裝版與安裝版；同步 `scripts/build_docs.py`、`slides/FORMATS.md` 與異動紀錄。公開下載已實際下載並核對 SHA-256；本機網站建置及產出的下載連結檢查通過。執行檔來源與測試紀錄見 Release 的 `build-report.json`。

- 2026-12-05（Asia/Taipei）— 依老師要求，投影片下載頁更新為 JianBauDau Player 1.0.10（`ndhuccc/IDL115` 的 `player-v1.0.10`，新增 Tab／Shift+Tab 換頁），同時提供免安裝版與安裝版；同步 `scripts/build_docs.py`、`slides/FORMATS.md` 與異動紀錄。執行檔來源與測試紀錄見 Release 的 `build-report.json`。

- 2026-12-04 — IDL 教材勘誤：第 8 週 KP02 講義中英文的反向傳播引用改指第 3 週 KP06，第 2 週損失函數引用保留；第 14 週 KP06 講義補真後驗變異數首步為 0、取對數時單獨替換下端、最後取樣不加雜訊。此批只更新講義，相關簡報和配音未併入。

- 2026-12-03 07:41（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec10-kp01-attention-dynamic-weighting.jbd.json。來源任務 `kp01`（確認：使用者於 2026-12-03 要求「完成後請用以上所有修改後的簡報逐一替換課程網站上面現有的簡報。」，並追問 KP01 的重製版。）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-12-03 07:05（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 5 份成品配送到本課程：slides/lec10-kp02-seq2seq-context-bottleneck.jbd.json、slides/lec10-kp03-seq2seq-with-attention.jbd.json、slides/lec10-kp04-query-key-value.jbd.json、slides/lec10-kp05-self-attention.jbd.json、slides/lec10-kp06-attention-vision-speech.jbd.json。來源任務 `idl115-w10-publish`（確認：使用者於 2026-12-03 對話指示「完成後請用以上所有修改後的簡報逐一替換課程網站上面現有的簡報。」）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-12-02 — 左側講義選單的第 7 週自主學習單元依週次進度表標記顯示藍紫色，目前開啟的講義也使用相同樣式。

- 2026-12-02 — 老師指定第 7 週 KP01–KP07 全部改為自主學習。週次進度表加上雙語說明，七份講義開頭加註，講義主標題與投影片下載頁沿用藍紫色標示。

- 2026-12-02 11:29（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 8 份成品配送到本課程：slides/lec08-kp01-sequence-and-rnn-sharing-en.jbd.json、slides/lec08-kp02-bptt-state-gradient-en.jbd.json、slides/lec08-kp03-bptt-weight-update-en.jbd.json、slides/lec08-kp04-vanishing-exploding-gradients-en.jbd.json、slides/lec08-kp05-early-remedies-leaky-esn-en.jbd.json、slides/lec08-kp06-lstm-gates-and-cec-en.jbd.json、slides/lec08-kp07-lstm-variants-gru-mgu-en.jbd.json、slides/lec08-kp08-bidirectional-and-elmo-en.jbd.json。來源任務 `english-infographics`（確認：使用者於 2026-12-02 在本對話明確要求把第 8 週英文版簡報上架至課程網站供學生下載。）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-12-02 08:55（Asia/Taipei）— 自主學習單元沿用圖型識別課程的標記與配色。進度表中講義或簡報連結後的 `{ .self-study }` 標記會讓講義主標題及投影片下載表教材名稱以藍紫色顯示。

- 2026-12-02 08:42（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 8 份成品配送到本課程：slides/lec08-kp01-sequence-and-rnn-sharing.jbd.json、slides/lec08-kp02-bptt-state-gradient.jbd.json、slides/lec08-kp03-bptt-weight-update.jbd.json、slides/lec08-kp04-vanishing-exploding-gradients.jbd.json、slides/lec08-kp05-early-remedies-leaky-esn.jbd.json、slides/lec08-kp06-lstm-gates-and-cec.jbd.json、slides/lec08-kp07-lstm-variants-gru-mgu.jbd.json、slides/lec08-kp08-bidirectional-and-elmo.jbd.json。來源任務 `course-site-publication`（確認：使用者 2026-12-02 在本對話明確要求更新 ndhuccc/idl-2026-fall 的新版 JBD 簡報、上架 MP4，並標示 KP05 為自主學習單元。）；配套 MP4 使用版次網址，課程進度表及 KP05 講義標示「自主學習單元」。

- 2026-11-30（Asia/Taipei）— 依老師要求，投影片下載頁更新為 JianBauDau Player 1.0.9（`ndhuccc/IDL115` 的 `player-v1.0.9`），同時提供免安裝版與安裝版；同步 `scripts/build_docs.py`、`slides/FORMATS.md` 與異動紀錄。公開下載已實際下載並核對 SHA-256；本機網站建置及產出的下載連結檢查通過。執行檔來源與測試紀錄見 Release 的 `build-report.json`。

- 2026-11-29（Asia/Taipei）— 依老師要求，投影片下載頁更新為 JianBauDau Player 1.0.8（`ndhuccc/IDL115` 的 `player-v1.0.8`），同時提供免安裝版與安裝版；同步 `scripts/build_docs.py`、`slides/FORMATS.md` 與異動紀錄。兩個公開下載均已實際下載並核對 SHA-256；本機網站建置及產出的下載連結檢查通過。執行檔來源與測試紀錄見 Release 的 `build-report.json`。

- 2026-11-25 — 第 6 週重新編號（老師指示：LeNet 需要步幅、補邊、池化與先驗，放到最後）：原 KP02 LeNet → KP10，原 KP03–KP10 → KP02–KP09。以 git mv 改名講義 10 份、中英文簡報 20 份、圖檔與畫圖程式；講義內文編號、序數（第二～第九個知識點）、KP01 的本週路線、KP02 與 KP10 的開場改寫；來源編號（CCC-LNS 第4章 KPnn）保持不變。中英文簡報只改標題與頁內文字的編號；中文旁白 9 段「第 N 個知識點」用 Edge TTS zh-TW-HsiaoChenNeural（+0%，與原片段速度相符）重新配音，英文旁白沒有提到編號。KP00 全章地圖（無配音）五個階段改為 KP01–02、KP03–05、KP06–07、KP08–09、KP10，閱讀順序改為依編號。第 7 週講義引用的第 6 週編號、進度表第 6、7 週已更新；lecture_videos.toml 只改鍵名，影片網址與影片內容仍是舊編號。jbd-maker 內的第 6 週來源檔仍是舊編號，之後在 jbd-maker 重做時要照新編號。
- 2026-11-25 — 第 6 週 KP01–KP10 中英文共 20 份簡報套用 infographic-highlight-voiceover 1.7.1。2,238 個高光框改為琥珀色實線光暈與虛線外框。已逐段核對 3,342 段逐字稿、內嵌音檔與步驟時序，均與前版一致。

- 2026-11-25 — 調整第 6 週 KP06 英文圖例字級與標籤，並驗證逐步提示與內嵌旁白。

- 2026-11-25 — 調整第 6 週 KP04 英文圖例字級與標籤，並驗證逐步提示與內嵌旁白。

- 2026-11-25 — 第 6 週 KP10 英文簡報依新版中文逐步翻譯；更新 113 段英文字幕、講者備註與 Edge TTS 女聲旁白。課程檔案為 `slides/lec06-kp10-infinitely-strong-prior-gap-en.jbd.json`。

- 2026-11-25 — 第 6 週 KP09 英文簡報依新版中文逐步翻譯；更新 115 段英文字幕、講者備註與 Edge TTS 女聲旁白。課程檔案為 `slides/lec06-kp09-pooling-invariance-downsampling-en.jbd.json`。

- 2026-11-25 — 第 6 週 KP08 英文簡報依新版中文逐步翻譯；更新 182 段英文字幕、講者備註與 Edge TTS 女聲旁白。課程檔案為 `slides/lec06-kp08-detector-and-pooling-en.jbd.json`。

- 2026-11-25 — 第 6 週 KP07 英文簡報依新版中文逐步翻譯；更新 185 段英文字幕、講者備註與 Edge TTS 女聲旁白。課程檔案為 `slides/lec06-kp07-stride-channels-padding-output-size-en.jbd.json`。

- 2026-11-25 — 第 6 週 KP06 英文簡報依新版中文逐步翻譯；更新 244 段英文字幕、講者備註與 Edge TTS 女聲旁白。課程檔案為 `slides/lec06-kp06-translation-equivariance-en.jbd.json`。

- 2026-11-25 — 第 6 週 KP05 英文簡報依新版中文逐步翻譯；更新 121 段英文字幕、講者備註與 Edge TTS 女聲旁白。課程檔案為 `slides/lec06-kp05-sparse-connectivity-parameter-sharing-en.jbd.json`。

- 2026-11-25 — 第 6 週 KP04 英文簡報依新版中文逐步翻譯；更新 155 段英文字幕、講者備註與 Edge TTS 女聲旁白。課程檔案為 `slides/lec06-kp04-discrete-conv-cross-correlation-en.jbd.json`。

- 2026-11-25 — 第 6 週 KP03 英文簡報依新版中文逐步翻譯；更新 200 段英文字幕、講者備註與 Edge TTS 女聲旁白。課程檔案為 `slides/lec06-kp03-conv-layer-three-stages-en.jbd.json`。

- 2026-11-25 — 第 6 週 KP02 英文簡報依新版中文逐步翻譯；更新 167 段英文字幕、講者備註與 Edge TTS 女聲旁白。課程檔案為 `slides/lec06-kp02-lenet-cnn-skeleton-en.jbd.json`。

- 2026-11-25 — 第 6 週 KP01 英文簡報依新版中文逐步翻譯；更新 189 段英文字幕、講者備註與 Edge TTS 女聲旁白。課程檔案為 `slides/lec06-kp01-cnn-vs-flatten-mlp-en.jbd.json`。

- 2026-11-25：第 6 週 KP02～KP10 的中文簡報更新為逐步配音版，沿用課表原有連結。已核對 KP01～KP10 共 10 份、1,671 段旁白。

- 2026-11-24 18:40（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec06-kp01-cnn-vs-flatten-mlp.jbd.json。來源任務 `idl115-kp01-narration-release-6f399e5fc0`（確認：老師於 2026-11-24 指示將完成配音的版本推送到課程並替換現有簡報）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-23 21:19（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 8 份成品配送到本課程：slides/lec14-kp01-diffusion-intro.jbd.json、slides/lec14-kp02-forward-closed-form.jbd.json、slides/lec14-kp03-backward-elbo.jbd.json、slides/lec14-kp04-denoising-posterior.jbd.json、slides/lec14-kp05-ddpm-algorithms.jbd.json、slides/lec14-kp06-improved-ddpm.jbd.json、slides/lec14-kp07-conditional-guidance.jbd.json、slides/lec14-kp08-sde-score.jbd.json。來源任務 `zindex-fix`（確認：使用者 2026-11-23 於對話指示「其餘 110 份也批次修好」並換上課程網站）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-23 21:19（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 8 份成品配送到本課程：slides/lec13-kp01-gan-intro.jbd.json、slides/lec13-kp02-minimax-loss.jbd.json、slides/lec13-kp03-optimal-d-jsd.jbd.json、slides/lec13-kp04-nash-equilibrium.jbd.json、slides/lec13-kp05-cgan-dcgan-latent.jbd.json、slides/lec13-kp06-mode-collapse.jbd.json、slides/lec13-kp07-wgan-losses.jbd.json、slides/lec13-kp08-mle-fgan-bayes.jbd.json。來源任務 `zindex-fix`（確認：使用者 2026-11-23 於對話指示「其餘 110 份也批次修好」並換上課程網站）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-23 21:19（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 7 份成品配送到本課程：slides/lec12-kp01-autoencoder.jbd.json、slides/lec12-kp02-latent-posterior.jbd.json、slides/lec12-kp03-elbo.jbd.json、slides/lec12-kp04-em.jbd.json、slides/lec12-kp05-vae-architecture.jbd.json、slides/lec12-kp06-vae-training.jbd.json、slides/lec12-kp07-test-variants.jbd.json。來源任務 `zindex-fix`（確認：使用者 2026-11-23 於對話指示「其餘 110 份也批次修好」並換上課程網站）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-23 21:19（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 7 份成品配送到本課程：slides/lec11-kp01-transformer-overview.jbd.json、slides/lec11-kp02-positional-encoding.jbd.json、slides/lec11-kp03-multi-head-attention.jbd.json、slides/lec11-kp04-residual-layernorm-ffn.jbd.json、slides/lec11-kp05-decoder.jbd.json、slides/lec11-kp06-why-no-rnn.jbd.json、slides/lec11-kp07-efficient-attention.jbd.json。來源任務 `zindex-fix`（確認：使用者 2026-11-23 於對話指示「其餘 110 份也批次修好」並換上課程網站）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-23 21:19（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 6 份成品配送到本課程：slides/lec10-kp01-attention-dynamic-weighting.jbd.json、slides/lec10-kp02-seq2seq-context-bottleneck.jbd.json、slides/lec10-kp03-seq2seq-with-attention.jbd.json、slides/lec10-kp04-query-key-value.jbd.json、slides/lec10-kp05-self-attention.jbd.json、slides/lec10-kp06-attention-vision-speech.jbd.json。來源任務 `zindex-fix`（確認：使用者 2026-11-23 於對話指示「其餘 110 份也批次修好」並換上課程網站）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-23 21:19（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 8 份成品配送到本課程：slides/lec08-kp01-sequence-and-rnn-sharing.jbd.json、slides/lec08-kp02-bptt-state-gradient.jbd.json、slides/lec08-kp03-bptt-weight-update.jbd.json、slides/lec08-kp04-vanishing-exploding-gradients.jbd.json、slides/lec08-kp05-early-remedies-leaky-esn.jbd.json、slides/lec08-kp06-lstm-gates-and-cec.jbd.json、slides/lec08-kp07-lstm-variants-gru-mgu.jbd.json、slides/lec08-kp08-bidirectional-and-elmo.jbd.json。來源任務 `zindex-fix`（確認：使用者 2026-11-23 於對話指示「其餘 110 份也批次修好」並換上課程網站）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-23 21:19（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 14 份成品配送到本課程：slides/lec07-kp01-weight-initialization-infographic-voiced-en.jbd.json、slides/lec07-kp01-weight-initialization-infographic-voiced.jbd.json、slides/lec07-kp02-imagenet-alexnet-infographic-voiced-en.jbd.json、slides/lec07-kp02-imagenet-alexnet-infographic-voiced.jbd.json、slides/lec07-kp03-vgg-infographic-voiced-en.jbd.json、slides/lec07-kp03-vgg-infographic-voiced.jbd.json、slides/lec07-kp04-inception-googlenet-infographic-voiced-en.jbd.json、slides/lec07-kp04-inception-googlenet-infographic-voiced.jbd.json、slides/lec07-kp05-unet-infographic-voiced-en.jbd.json、slides/lec07-kp05-unet-infographic-voiced.jbd.json、slides/lec07-kp06-resnet-residual-learning-infographic-voiced-en.jbd.json、slides/lec07-kp06-resnet-residual-learning-infographic-voiced.jbd.json、slides/lec07-kp07-densenet-and-beyond-infographic-voiced-en.jbd.json、slides/lec07-kp07-densenet-and-beyond-infographic-voiced.jbd.json。來源任務 `zindex-fix`（確認：使用者 2026-11-23 於對話指示「其餘 110 份也批次修好」並換上課程網站）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-23 21:19（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 10 份成品配送到本課程：slides/lec04-kp01-data-splits-and-cheating.jbd.json、slides/lec04-kp02-bias-variance-mse.jbd.json、slides/lec04-kp03-true-model-and-noise-floor.jbd.json、slides/lec04-kp04-test-error-decomposition.jbd.json、slides/lec04-kp05-overfitting-underfitting-generalization.jbd.json、slides/lec04-kp06-cross-validation.jbd.json、slides/lec04-kp07-09-regularization-infographic.jbd.json、slides/lec04-kp10-early-stopping.jbd.json、slides/lec04-kp11-dropout.jbd.json、slides/lec04-kp12-batch-normalization.jbd.json。來源任務 `zindex-fix`（確認：使用者 2026-11-23 於對話指示「其餘 110 份也批次修好」並換上課程網站）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-23（Asia/Taipei）— 依老師要求，投影片下載頁更新為 JianBauDau Player 1.0.7（`ndhuccc/IDL115` 的 `player-v1.0.7`），同時提供免安裝版與安裝版；同步 `scripts/build_docs.py`、`slides/FORMATS.md` 與異動紀錄。兩個公開下載均已實際下載並核對 SHA-256；本機網站建置及產出的下載連結檢查通過。執行檔來源與測試紀錄見 Release 的 `build-report.json`。

- 2026-11-22（Asia/Taipei）— 修正課程網站網頁版簡報的高光框偏移：`.agents/skills/slides-to-html/scripts/jbd_to_html.mjs` 的文字節點由貼齊頂端改為上下置中（`.n.text{align-items:center;align-items:safe center;…}`，與 JianBauDau 播放器及 pr-2026-fall 相同）。原因：琥珀色高光框依播放器的置中排版計算，網頁版文字貼頂時字會往上跑、框看起來往下偏。驗證：圖型識別第 5 週 KP02–KP06 共 70 個框，修正前 29 個偏移超過 6px，修正後剩 3 個，經檢查都是刻意多框住圖形或整張卡片，不是偏移。網站重建後生效，簡報檔不需重做。
- 2026-11-22 19:27（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec07-kp01-weight-initialization-infographic-voiced.jbd.json。來源任務 `kp01-p3-derivation-fix`（確認：使用者 2026-11-22 在對話中收到 v2 簡報後指示「配送到課程 repo」，並選擇取代同名檔）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-20 19:26（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec06-kp04-discrete-conv-cross-correlation.jbd.json。來源任務 `kp04-jbd`（確認：使用者 2026-11-20 在對話中要求「把KP04推送到課程網站替換現有簡報檔」,並選擇「轉成 JBD 取代中文版」）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-16 — 教材勘誤：U-Net 第 4 題中英文均明確限定原始不補邊版本，輸出小於輸入（572→388），並修正開場與解析；批次正規化中英文先備改為第 3 週 KP08。以 GitHub 連接器更新來源；CLI 網路受限，未執行本機完整建置，網站部署須另核對。
- 2026-11-16 03:35（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec14-kp08-sde-score.jbd.json。來源任務 `kp08-explanatory-voiceover`（確認：使用者 2026-11-16 於對話說「上架」）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-16 02:43（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec14-kp07-conditional-guidance.jbd.json。來源任務 `kp07-explanatory-voiceover`（確認：使用者 2026-11-16 於對話說「上架」）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-15 20:35（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec14-kp06-improved-ddpm.jbd.json。來源任務 `kp06-explanatory-voiceover`（確認：使用者 2026-11-16 於對話說「上架」）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-15 18:41（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec14-kp05-ddpm-algorithms.jbd.json。來源任務 `kp05-explanatory-voiceover`（確認：使用者 2026-11-16 於對話說「上架」）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-15 17:46（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec14-kp04-denoising-posterior.jbd.json。來源任務 `kp04-explanatory-voiceover`（確認：使用者 2026-11-16 於對話說「上架」）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-15 17:04（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec14-kp03-backward-elbo.jbd.json。來源任務 `kp03-explanatory-voiceover`（確認：使用者 2026-11-16 於對話說「上架」）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-15 15:31（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec14-kp02-forward-closed-form.jbd.json。來源任務 `kp02-explanatory-voiceover`（確認：使用者 2026-11-16 於對話說「上架」）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-15 14:49（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec14-kp01-diffusion-intro.jbd.json。來源任務 `kp01-explanatory-voiceover`（確認：使用者 2026-11-16 於對話說「上架」）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-15 14:28（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 27 份成品配送到本課程：lectures/lec14-kp01-diffusion-intro.md、lectures/lec14-kp02-forward-closed-form.md、lectures/lec14-kp03-backward-elbo.md、lectures/lec14-kp04-denoising-posterior.md、lectures/lec14-kp05-ddpm-algorithms.md、lectures/lec14-kp06-improved-ddpm.md、lectures/lec14-kp07-conditional-guidance.md、lectures/lec14-kp08-sde-score.md、assets/figures/lec14-kp01-forward-backward.png、assets/figures/lec14-kp01-pipelines.png、assets/figures/lec14-kp01-trajectories.png、assets/figures/lec14-kp02-schedule.png、assets/figures/lec14-kp02-step-vs-jump.png、assets/figures/lec14-kp03-elbo-terms.png、assets/figures/lec14-kp03-small-vs-large-step.png、assets/figures/lec14-kp03-two-chains.png、assets/figures/lec14-kp04-posterior.png、assets/figures/lec14-kp04-target-scale.png、assets/figures/lec14-kp05-samples.png、assets/figures/lec14-kp05-training.png、assets/figures/lec14-kp05-weights.png、assets/figures/lec14-kp06-few-steps.png、assets/figures/lec14-kp06-schedules.png、assets/figures/lec14-kp07-guidance.png、assets/figures/lec14-kp07-ilvr.png、assets/figures/lec14-kp08-paths.png、assets/figures/lec14-kp08-samples.png。來源任務 `diffusion-lecture-notes`（確認：使用者 2026-11-15 於對話說「上架」）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-15 12:11（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec13-kp08-mle-fgan-bayes.jbd.json。來源任務 `kp08-explanatory-voiceover`（確認：使用者 2026-11-15 於對話說「上架」）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-15 11:50（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec13-kp07-wgan-losses.jbd.json。來源任務 `kp07-explanatory-voiceover`（確認：使用者 2026-11-15 於對話說「上架」）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-15 11:28（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec13-kp06-mode-collapse.jbd.json。來源任務 `kp06-explanatory-voiceover`（確認：使用者 2026-11-15 於對話說「上架」）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-15 10:58（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec13-kp05-cgan-dcgan-latent.jbd.json。來源任務 `kp05-explanatory-voiceover`（確認：使用者 2026-11-15 於對話說「上架」）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-15 10:25（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec13-kp04-nash-equilibrium.jbd.json。來源任務 `kp04-explanatory-voiceover`（確認：使用者 2026-11-15 於對話說「上架」）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-15 09:04（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec13-kp03-optimal-d-jsd.jbd.json。來源任務 `kp03-explanatory-voiceover`（確認：使用者 2026-11-15 於對話說「上架」）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-15 08:39（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec13-kp02-minimax-loss.jbd.json。來源任務 `kp02-explanatory-voiceover`（確認：使用者 2026-11-15 於對話說「上架」）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-15 08:19（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec13-kp01-gan-intro.jbd.json。來源任務 `kp01-explanatory-voiceover`（確認：使用者 2026-11-15 於對話說「上架」）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-15 07:44（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 31 份成品配送到本課程：lectures/lec13-kp01-gan-intro.md、lectures/lec13-kp02-minimax-loss.md、lectures/lec13-kp03-optimal-d-jsd.md、lectures/lec13-kp04-nash-equilibrium.md、lectures/lec13-kp05-cgan-dcgan-latent.md、lectures/lec13-kp06-mode-collapse.md、lectures/lec13-kp07-wgan-losses.md、lectures/lec13-kp08-mle-fgan-bayes.md、assets/figures/lec13-kp01-architecture.png、assets/figures/lec13-kp01-toy-training.png、assets/figures/lec13-kp02-far-start.png、assets/figures/lec13-kp02-saturation.png、assets/figures/lec13-kp02-value-surface.png、assets/figures/lec13-kp03-jsd-shift.png、assets/figures/lec13-kp03-optimal-d.png、assets/figures/lec13-kp03-pointwise.png、assets/figures/lec13-kp04-gan-oscillation.png、assets/figures/lec13-kp04-trajectories.png、assets/figures/lec13-kp04-vector-field.png、assets/figures/lec13-kp05-cgan.png、assets/figures/lec13-kp05-dcgan-shapes.png、assets/figures/lec13-kp05-lerp-slerp.png、assets/figures/lec13-kp06-coverage.png、assets/figures/lec13-kp06-kl-direction.png、assets/figures/lec13-kp06-ring-samples.png、assets/figures/lec13-kp07-critic.png、assets/figures/lec13-kp07-jsd-vs-w.png、assets/figures/lec13-kp07-score-gradient.png、assets/figures/lec13-kp08-f-functions.png、assets/figures/lec13-kp08-fenchel-bound.png、assets/figures/lec13-kp08-implicit-manifold.png。來源任務 `gan-lecture-notes`（確認：使用者 2026-11-15 於對話說「上架」）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-15 01:24（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec12-kp07-test-variants.jbd.json。來源任務 `kp07-explanatory-voiceover`（確認：使用者 2026-11-15 在對話中說「上架」（第 12 週 KP07 1.4.0 版配音簡報））；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-15 00:48（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec12-kp06-vae-training.jbd.json。來源任務 `kp06-explanatory-voiceover`（確認：使用者 2026-11-15 在對話中說「上架」（第 12 週 KP06 1.4.0 版配音簡報））；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-14 19:09（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec12-kp05-vae-architecture.jbd.json。來源任務 `kp05-explanatory-voiceover`（確認：使用者 2026-11-14 在對話中說「上架」（第 12 週 KP05 1.4.0 版配音簡報））；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-14 16:59（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec12-kp04-em.jbd.json。來源任務 `kp04-explanatory-voiceover`（確認：使用者 2026-11-14 在對話中說「上架」（第 12 週 KP04 1.4.0 版配音簡報））；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-14 16:28（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec12-kp03-elbo.jbd.json。來源任務 `kp03-explanatory-voiceover`（確認：使用者 2026-11-14 在對話中說「上架」（第 12 週 KP03 1.4.0 版配音簡報））；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-14 15:59（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec12-kp02-latent-posterior.jbd.json。來源任務 `kp02-explanatory-voiceover`（確認：使用者 2026-11-14 在對話中說「上架」（第 12 週 KP02 1.4.0 版配音簡報））；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-14 14:55（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec12-kp01-autoencoder.jbd.json。來源任務 `kp01-explanatory-voiceover`（確認：使用者 2026-11-14 在對話中說「上架」（第 12 週 KP01 1.4.0 版配音簡報））；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-14 14:28（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 23 份成品配送到本課程：lectures/lec12-kp01-autoencoder.md、lectures/lec12-kp02-latent-posterior.md、lectures/lec12-kp03-elbo.md、lectures/lec12-kp04-em.md、lectures/lec12-kp05-vae-architecture.md、lectures/lec12-kp06-vae-training.md、lectures/lec12-kp07-test-variants.md、assets/figures/lec12-kp01-latent-holes.png、assets/figures/lec12-kp01-linear-bottleneck.png、assets/figures/lec12-kp02-bayes-posterior.png、assets/figures/lec12-kp02-best-gaussian.png、assets/figures/lec12-kp03-elbo-gap.png、assets/figures/lec12-kp03-elbo-terms.png、assets/figures/lec12-kp04-em-fit.png、assets/figures/lec12-kp04-em-stairs.png、assets/figures/lec12-kp05-architecture.png、assets/figures/lec12-kp05-latent-coverage.png、assets/figures/lec12-kp06-mc-estimates.png、assets/figures/lec12-kp06-reparameterization.png、assets/figures/lec12-kp06-training-curves.png、assets/figures/lec12-kp07-beta-sweep.png、assets/figures/lec12-kp07-blur.png、assets/figures/lec12-kp07-test-phase.png。來源任務 `vae-lecture-notes`（確認：使用者 2026-11-14 在對話中說「上架」（第 12 週 KP01–KP07 講義））；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-14 11:48（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec11-kp07-efficient-attention.jbd.json。來源任務 `kp07-explanatory-voiceover`（確認：使用者 2026-11-14 在對話中說「上架」（第 11 週 KP07 1.4.0 版配音簡報））；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-14 11:12（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec11-kp06-why-no-rnn.jbd.json。來源任務 `kp06-explanatory-voiceover`（確認：使用者 2026-11-14 在對話中說「上架」（第 11 週 KP06 1.4.0 版配音簡報））；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-14 10:51（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec11-kp05-decoder.jbd.json。來源任務 `kp05-explanatory-voiceover`（確認：使用者 2026-11-14 在對話中說「上架」（第 11 週 KP05 1.4.0 版配音簡報））；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-14 10:15（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec11-kp04-residual-layernorm-ffn.jbd.json。來源任務 `kp04-explanatory-voiceover`（確認：使用者 2026-11-15 在對話中說「上架」（第 11 週 KP04 1.4.0 版配音簡報））；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-14 09:51（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec11-kp03-multi-head-attention.jbd.json。來源任務 `kp03-explanatory-voiceover`（確認：使用者 2026-11-15 在對話中說「上架」（第 11 週 KP03 1.4.0 版配音簡報））；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-14 08:33（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec11-kp02-positional-encoding.jbd.json。來源任務 `kp02-explanatory-voiceover`（確認：使用者 2026-11-15 在對話中說「上架」（第 11 週 KP02 1.4.0 版配音簡報））；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-14 08:15（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec11-kp01-transformer-overview.jbd.json。來源任務 `kp01-explanatory-voiceover`（確認：使用者 2026-11-15 在對話中說「上架」（第 11 週 KP01 1.4.0 版配音簡報））；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-14 07:50（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 21 份成品配送到本課程：lectures/lec11-kp01-transformer-overview.md、lectures/lec11-kp02-positional-encoding.md、lectures/lec11-kp03-multi-head-attention.md、lectures/lec11-kp04-residual-layernorm-ffn.md、lectures/lec11-kp05-decoder.md、lectures/lec11-kp06-why-no-rnn.md、lectures/lec11-kp07-efficient-attention.md、assets/figures/lec11-kp01-architecture.png、assets/figures/lec11-kp01-permutation.png、assets/figures/lec11-kp02-pe-waves.png、assets/figures/lec11-kp02-relative-offset.png、assets/figures/lec11-kp03-heads-vs-single.png、assets/figures/lec11-kp03-mha-shapes.png、assets/figures/lec11-kp04-ln-vs-bn.png、assets/figures/lec11-kp04-residual-gradient.png、assets/figures/lec11-kp05-causal-mask.png、assets/figures/lec11-kp05-temperature.png、assets/figures/lec11-kp06-cost-vs-n.png、assets/figures/lec11-kp06-path-length.png、assets/figures/lec11-kp07-random-features.png、assets/figures/lec11-kp07-sparse-patterns.png。來源任務 `transformer-lecture-notes`（確認：使用者 2026-11-14 在對話中說「上架」（第 11 週 KP01–KP07 講義））；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-14 05:22（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec10-kp06-attention-vision-speech.jbd.json。來源任務 `kp06-explanatory-voiceover`（確認：使用者 2026-11-14 在對話中說「上架」（第 10 週 KP06 圖解配音簡報））；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-14 05:07（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec10-kp05-self-attention.jbd.json。來源任務 `kp05-explanatory-voiceover`（確認：使用者 2026-11-14 在對話中說「上架」（第 10 週 KP05 圖解配音簡報））；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-14 04:14（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec10-kp04-query-key-value.jbd.json。來源任務 `kp04-explanatory-voiceover`（確認：使用者 2026-11-14 在對話中說「上架」（第 10 週 KP04 圖解配音簡報））；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-13 21:23（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec10-kp03-seq2seq-with-attention.jbd.json。來源任務 `kp03-explanatory-voiceover`（確認：使用者 2026-11-14 在對話中說「上架」（第 10 週 KP03 圖解配音簡報））；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-13 20:49（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec10-kp02-seq2seq-context-bottleneck.jbd.json。來源任務 `kp02-explanatory-voiceover`（確認：使用者 2026-11-14 在對話中說「上架」（第 10 週 KP02 圖解配音簡報））；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-13 20:05（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec10-kp01-attention-dynamic-weighting.jbd.json。來源任務 `kp01-explanatory-voiceover`（確認：使用者 2026-11-14 在對話中說「上架」（第 10 週 KP01 1.4.0 版配音簡報））；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-13 19:20（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 18 份成品配送到本課程：lectures/lec10-kp01-attention-dynamic-weighting.md、lectures/lec10-kp02-seq2seq-context-bottleneck.md、lectures/lec10-kp03-seq2seq-with-attention.md、lectures/lec10-kp04-query-key-value.md、lectures/lec10-kp05-self-attention.md、lectures/lec10-kp06-attention-vision-speech.md、assets/figures/lec10-kp01-softmax-sharpness.png、assets/figures/lec10-kp01-weighted-average.png、assets/figures/lec10-kp02-early-words-fade.png、assets/figures/lec10-kp02-seq2seq-bottleneck.png、assets/figures/lec10-kp03-alignment-matrix.png、assets/figures/lec10-kp03-one-step.png、assets/figures/lec10-kp04-hard-vs-soft.png、assets/figures/lec10-kp04-similarity-measures.png、assets/figures/lec10-kp05-scaling.png、assets/figures/lec10-kp05-three-word-attention.png、assets/figures/lec10-kp06-channel-attention.png、assets/figures/lec10-kp06-spatial-attention.png。來源任務 `self-attention-lecture-notes`（確認：使用者 2026-11-14 在對話中說「上架」（第 10 週 KP01–KP06 講義））；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-13 18:39（Asia/Taipei）— 老師要求移除第 7 週英文導學版：刪除 KP01–KP07 的 slides/lec07-kpNN-*-en.jbd.json 共 7 份；7 份講義的英文投影片連結改指向英文圖解配音版（-infographic-voiced-en）。第 7 週中英文現在都只有圖解配音版。

- 2026-11-13 18:34（Asia/Taipei）— 老師要求第 7 週每個 KP 只保留圖解配音版：移除 KP01–KP07 的中文導學版 7 份（slides/lec07-kpNN-*.jbd.json）；英文導學版（-en）與中英文圖解配音版保留（老師選擇只刪中文導學版）。schedule.md 第 7 週與 7 份講義的中文投影片連結改指向圖解配音版。scripts/build_docs.py 小改（老師同意）：只有英文版、沒有中文配對的 -en 簡報，在下載頁以「KPNN 標題＋英文標題」為名、放在 English 欄。


- 2026-11-13 18:26（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec08-kp01-sequence-and-rnn-sharing.jbd.json。來源任務 `kp01-explanatory-voiceover`（確認：使用者 2026-11-14 在對話中說「上架」（KP01 1.4.0 版配音簡報））；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-13 17:58（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec08-kp02-bptt-state-gradient.jbd.json。來源任務 `kp02-explanatory-voiceover`（確認：使用者 2026-11-14 在對話中說「上架」（KP02 1.4.0 版配音簡報））；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-13 16:48（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec08-kp03-bptt-weight-update.jbd.json。來源任務 `kp03-explanatory-voiceover`（確認：使用者 2026-11-14 在對話中說「上架」（KP03 1.4.0 版配音簡報））；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-13 15:40（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec08-kp05-early-remedies-leaky-esn.jbd.json。來源任務 `kp05-explanatory-voiceover`（確認：使用者 2026-11-14 於對話中說「上架」（KP05 infographic-maker 1.4.0 配音版，取代網站上的 KP05））；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-13 14:52（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec08-kp08-bidirectional-and-elmo.jbd.json。來源任務 `kp08-explanatory-voiceover`（確認：使用者 2026-11-14 於對話中說「上架」（KP08 infographic-maker 1.4.0 配音版，取代網站上的 KP08））；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-13 13:29（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec08-kp07-lstm-variants-gru-mgu.jbd.json。來源任務 `kp07-explanatory-voiceover`（確認：使用者 2026-11-14 於對話中說「上架」（KP07 infographic-maker 1.4.0 配音版，取代網站上的 KP07））；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-13 12:05（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec08-kp06-lstm-gates-and-cec.jbd.json。來源任務 `kp06-explanatory-voiceover`（確認：使用者 2026-11-13 於對話中說「上架」（KP06 infographic-maker 1.4.0 配音版，取代網站上的 KP06））；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-13 10:23（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec08-kp04-vanishing-exploding-gradients.jbd.json。來源任務 `kp04-explanatory-r4-voiceover`（確認：使用者 2026-11-13 於對話中說「上架」（KP04 r4 配音版，取代網站上的 KP04））；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-13 08:31（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec08-kp06-lstm-gates-and-cec.jbd.json。來源任務 `kp06-cell-diagram-voiceover`（確認：使用者 2026-11-13 看過新第 3 頁與配音預覽影片後說「上架」（取代現有 KP06 配音版））；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-13 06:37（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 7 份成品配送到本課程：slides/lec08-kp02-bptt-state-gradient.jbd.json、slides/lec08-kp03-bptt-weight-update.jbd.json、slides/lec08-kp04-vanishing-exploding-gradients.jbd.json、slides/lec08-kp05-early-remedies-leaky-esn.jbd.json、slides/lec08-kp06-lstm-gates-and-cec.jbd.json、slides/lec08-kp07-lstm-variants-gru-mgu.jbd.json、slides/lec08-kp08-bidirectional-and-elmo.jbd.json。來源任務 `highlight-voiceover-kps`（確認：使用者 2026-11-13 看過 KP02–KP08 預覽影片後說「上架」（取代無聲版））；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-13 02:40（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec08-kp01-sequence-and-rnn-sharing.jbd.json。來源任務 `highlight-voiceover-kps`（確認：使用者 2026-11-13 看過 KP01 試做影片後說「上架」（取代無聲版，先前已選定））；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-13 01:59（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 3 份成品配送到本課程：slides/lec08-kp06-lstm-gates-and-cec.jbd.json、slides/lec08-kp07-lstm-variants-gru-mgu.jbd.json、slides/lec08-kp08-bidirectional-and-elmo.jbd.json。來源任務 `kp06-08-infographic`（確認：使用者 2026-11-13 說「好，上架」）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-13 01:34（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 3 份成品配送到本課程：slides/lec08-kp03-bptt-weight-update.jbd.json、slides/lec08-kp04-vanishing-exploding-gradients.jbd.json、slides/lec08-kp05-early-remedies-leaky-esn.jbd.json。來源任務 `kp03-05-infographic`（確認：使用者 2026-11-13 說「好，上架」）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-13 01:08（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec08-kp02-bptt-state-gradient.jbd.json。來源任務 `kp02-infographic`（確認：使用者 2026-11-13 於對話說「好，上架」）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-13 01:01（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec08-kp01-sequence-and-rnn-sharing.jbd.json。來源任務 `kp01-infographic`（確認：使用者 2026-11-13 於對話說「好，上架」）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-13 00:31（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 31 份成品配送到本課程：lectures/lec08-kp01-sequence-and-rnn-sharing.md、lectures/lec08-kp02-bptt-state-gradient.md、lectures/lec08-kp03-bptt-weight-update.md、lectures/lec08-kp04-vanishing-exploding-gradients.md、lectures/lec08-kp05-early-remedies-leaky-esn.md、lectures/lec08-kp06-lstm-gates-and-cec.md、lectures/lec08-kp07-lstm-variants-gru-mgu.md、lectures/lec08-kp08-bidirectional-and-elmo.md、assets/figures/lec08-kp01-memory.png、assets/figures/lec08-kp01-unrolled.png、assets/figures/lec08-kp02-delta-parts.png、assets/figures/lec08-kp02-loss-sum.png、assets/figures/lec08-kp02-two-paths.png、assets/figures/lec08-kp03-learning-rate.png、assets/figures/lec08-kp03-step-sums.png、assets/figures/lec08-kp03-vec-kron.png、assets/figures/lec08-kp04-clipping.png、assets/figures/lec08-kp04-power-decay.png、assets/figures/lec08-kp04-tanh-factor.png、assets/figures/lec08-kp05-esn.png、assets/figures/lec08-kp05-leaky.png、assets/figures/lec08-kp05-retention.png、assets/figures/lec08-kp06-cec.png、assets/figures/lec08-kp06-cell.png、assets/figures/lec08-kp06-sigmoid-gates.png、assets/figures/lec08-kp07-cell-growth.png、assets/figures/lec08-kp07-gru-mix.png、assets/figures/lec08-kp07-params.png、assets/figures/lec08-kp08-birnn.png、assets/figures/lec08-kp08-elmo-mix.png、assets/figures/lec08-kp08-later-context.png。來源任務 `rnn-lecture-notes`（確認：使用者 2026-11-13 於對話說「好，上架」）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-12 21:10（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec04-kp05-overfitting-underfitting-generalization.jbd.json。來源任務 `kp05-highlight-voiceover`（確認：使用者 2026-11-13 於對話確認：第 4 週配音版全部上架，取代原本的無聲版（講者備註＝旁白逐字稿，可公開））；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-12 21:10（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 9 份成品配送到本課程：slides/lec04-kp01-data-splits-and-cheating.jbd.json、slides/lec04-kp02-bias-variance-mse.jbd.json、slides/lec04-kp03-true-model-and-noise-floor.jbd.json、slides/lec04-kp04-test-error-decomposition.jbd.json、slides/lec04-kp06-cross-validation.jbd.json、slides/lec04-kp10-early-stopping.jbd.json、slides/lec04-kp11-dropout.jbd.json、slides/lec04-kp12-batch-normalization.jbd.json、slides/lec04-kp07-09-regularization-infographic.jbd.json。來源任務 `highlight-voiceover-kps`（確認：使用者 2026-11-13 於對話確認：第 4 週配音版全部上架，取代原本的無聲版（講者備註＝旁白逐字稿，可公開））；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-12 12:15（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec04-kp10-early-stopping.jbd.json。來源任務 `kp10-zh-fix`（確認：使用者 2026-11-12 於對話中回覆「好，換上去」）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-12 12:11（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec04-kp10-early-stopping-en.jbd.json。來源任務 `kp10-infographic-en`（確認：使用者 2026-11-12 於對話中回覆「好，上架」）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-12 — 依老師要求，投影片下載頁更新為 JianBauDau Player 1.0.6（`ndhuccc/IDL115` 的 `player-v1.0.6`），同時提供免安裝版與安裝版；同步 `scripts/build_docs.py`、`slides/FORMATS.md` 與異動紀錄。兩個公開下載均已實際下載並核對 SHA-256；本機網站建置及產出的下載連結檢查通過。執行檔來源與測試紀錄見 Release 的 `build-report.json`。

- 2026-11-12 11:41（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 9 份成品配送到本課程：slides/lec04-kp01-data-splits-and-cheating-en.jbd.json、slides/lec04-kp02-bias-variance-mse-en.jbd.json、slides/lec04-kp03-true-model-and-noise-floor-en.jbd.json、slides/lec04-kp04-test-error-decomposition-en.jbd.json、slides/lec04-kp05-overfitting-underfitting-generalization-en.jbd.json、slides/lec04-kp06-cross-validation-en.jbd.json、slides/lec04-kp07-09-regularization-infographic-en.jbd.json、slides/lec04-kp11-dropout-en.jbd.json、slides/lec04-kp12-batch-normalization-en.jbd.json。來源任務 `infographic-en`（確認：使用者 2026-11-12 於對話中回覆「好，上架」）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-12 09:36（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 6 份成品配送到本課程：slides/lec04-kp01-data-splits-and-cheating.jbd.json、slides/lec04-kp02-bias-variance-mse.jbd.json、slides/lec04-kp03-true-model-and-noise-floor.jbd.json、slides/lec04-kp04-test-error-decomposition.jbd.json、slides/lec04-kp05-overfitting-underfitting-generalization.jbd.json、slides/lec04-kp06-cross-validation.jbd.json。來源任務 `kp01-06-infographic`（確認：使用者 2026-11-12 於對話說「簡報上架，取代舊版、刪掉英文版」）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。 依老師指示「取代舊版、刪掉英文版」：同名檔改為資訊圖表版，並移除 KP01–KP06 的 6 份 `-en.jbd.json`；`schedule.md` 與講義連結指向的檔名不變，不需修改。

- 2026-11-12（Asia/Taipei）— 依老師要求，`slides/lec04-kp10-early-stopping-infographic.jbd.json` 改名為 `slides/lec04-kp10-early-stopping.jbd.json`（內容不變）；`schedule.md` 與 KP10 講義第 9 行的連結同步改名。

- 2026-11-12（Asia/Taipei）— 依老師要求，第 4 週 KP10 也只留資訊圖表版：移除 `slides/lec04-kp10-early-stopping.jbd.json` 與 `slides/lec04-kp10-early-stopping-en.jbd.json`；`schedule.md` 的兩個 KP10 投影片連結合併為一個、`lectures/lec04-kp10-early-stopping.md` 第 9 行改為只連到 `slides/lec04-kp10-early-stopping-infographic.jbd.json`（講義其他內容不動）。

- 2026-11-12 06:38（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 2 份成品配送到本課程：slides/lec04-kp11-dropout.jbd.json、slides/lec04-kp12-batch-normalization.jbd.json。來源任務 `kp11-12-infographic`（確認：使用者 2026-11-12 於對話說「簡報上架」，並選擇「取代（同 KP07–09）」：刪除舊中英文版、只留資訊圖表版）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。 依老師選擇「取代（同 KP07–09）」：同名檔改為資訊圖表版，並移除 `slides/lec04-kp11-dropout-en.jbd.json`、`slides/lec04-kp12-batch-normalization-en.jbd.json`；`schedule.md` 與講義連結指向的檔名不變，不需修改。

- 2026-11-12 06:22（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec04-kp10-early-stopping-infographic.jbd.json。來源任務 `kp10-infographics`（確認：使用者於本對話明確要求：把簡報推送到 IDL-2026-FALL 的 GitHub 課程 repo）；以資訊圖表版新檔名並存；第四週進度表及KP10講義已加入入口。12頁教學備註僅有學習任務及來源，可隨成品公開。課程檢查0 FAIL；修正版僅移除未使用外層畫框，12頁內容節點與畫面不變。提交、同步與網站部署結果記於jbd-maker配送紀錄。

- 2026-11-12 05:56（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 1 份成品配送到本課程：slides/lec04-kp07-09-regularization-infographic.jbd.json。來源任務 `kp07-09-infographic`（確認：使用者 2026-11-11 於對話指示配送到第四週投影片下載頁，並選擇『取代：只留合併版』）；已於提交 5f0e585 推送。同次依使用者選擇「取代：只留合併版」移除 `slides/` 的第 4 週 KP07、KP08、KP09 舊簡報共 6 份（中、英文各 3 份），`schedule.md` 第 4 週投影片欄的三個連結合併為一個；講義 `lectures/lec04-kp07～kp09-*.md` 當時依指示不動；之後依使用者要求，只把三份講義第 9 行「下載本單元投影片」連結改指向合併版，其餘內容不動。`scripts/build_docs.py` 的下載頁標籤增加後備：沒有對應講義的簡報改用 `schedule.md` 投影片欄的「KPNN…」連結文字。

- 2026-11-11 18:35（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 7 份成品配送到本課程：slides/lec06-kp04-discrete-conv-cross-correlation.jbd.json、slides/lec06-kp05-sparse-connectivity-parameter-sharing.jbd.json、slides/lec06-kp06-translation-equivariance.jbd.json、slides/lec06-kp07-stride-channels-padding-output-size.jbd.json、slides/lec06-kp08-detector-and-pooling.jbd.json、slides/lec06-kp09-pooling-invariance-downsampling.jbd.json、slides/lec06-kp10-infinitely-strong-prior-gap.jbd.json。來源任務 `kp04-kp10-ef131`（確認：使用者 2026-11-11 在對話中要求「配送第 6 週 KP01–KP10 到課程網站」，並在選項中確認：取代中文同名檔（-en 不動）、講者備註與 9 位數權重個數可公開、複製提交並推送）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-11 18:35（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 3 份成品配送到本課程：slides/lec06-kp01-cnn-vs-flatten-mlp.jbd.json、slides/lec06-kp02-lenet-cnn-skeleton.jbd.json、slides/lec06-kp03-conv-layer-three-stages.jbd.json。來源任務 `kp01-kp03-ef132`（確認：使用者 2026-11-11 在對話中要求「配送第 6 週 KP01–KP10 到課程網站」，並在選項中確認：取代中文同名檔（-en 不動）、講者備註與 9 位數權重個數可公開、複製提交並推送）；本機複製完成，尚未提交／推送時請以 `deliver_to_course.py verify` 查實際狀態。

- 2026-11-11 13:11（Asia/Taipei）— 老師指示「不用修正，我想放棄推送你這版本，保留原來版本」：撤回第6週 KP04–KP10 v2 有聲簡報發布（4c0d5a4），恢復原簡報、七份講義的投影片入口與第6週進度表。以新增還原提交保留歷史；不繼續本輪下載頁修改或補發 KP01–KP03。

- 2026-11-11 10:08（Asia/Taipei）— 依「jbd-maker 中央工廠＋配送」流程，將 7 份成品配送到本課程：slides/lec06-kp04-discrete-conv-cross-correlation-ef-zh-voiced-v2.jbd.json、slides/lec06-kp05-sparse-connectivity-parameter-sharing-ef-zh-voiced-v2.jbd.json、slides/lec06-kp06-translation-equivariance-ef-zh-voiced-v2.jbd.json、slides/lec06-kp07-stride-channels-padding-output-size-ef-zh-voiced-v2.jbd.json、slides/lec06-kp08-detector-and-pooling-ef-zh-voiced-v2.jbd.json、slides/lec06-kp09-pooling-invariance-downsampling-ef-zh-voiced-v2.jbd.json、slides/lec06-kp10-infinitely-strong-prior-gap-ef-zh-voiced-v2.jbd.json。來源任務 `course-publish-kp04-kp10`（確認：使用者於 2026-11-11 在本對話明確指示「提交並推送這些講義和簡報到課程網站中」）；以新檔名保留既有版本，七份對應講義與進度表已連到新版。課程 check_slides 無 FAIL（七項教學旁白備註提醒），網站嚴格建置通過；七份 HTML 共 3078 個節點，格式／圖片／公式／外部請求錯誤皆為 0，縮字 0。配音檔正文與前階段相同，共 496 段；人工發音抽聽未執行。提交與部署結果由工廠任務配送紀錄追蹤。

- 2026-11-08 09:10（Asia/Taipei）— 老師決定:`textbook-lecture-notes`、`diagram-design`、`page-to-teaching-diagram`、`slides-to-four-panel-comics` 轉入 jbd-maker 中央工廠(jbd-maker 原本沒有同名技能,未覆蓋任何既有技能;兩個課程 repo 的這四個技能內容相同)。本 repo 內這四個技能已停用(加 `DISABLED.md`,未刪檔);`AGENTS.md` §5.1 改為講義由 jbd-maker 的 SOP-10 製作、確認後配送。`.github/workflows/v3-portability.yml` 維持現狀。

- 2026-11-08 08:47（Asia/Taipei）— 更正:`README.md` 是網站首頁(學生看得到),老師決定中央工廠＋配送的說明只放在 `AGENTS.md` §5.11,已從 `README.md` 移除該段。

- 2026-11-08 08:31（Asia/Taipei）— 老師決定:講義與簡報改由 jbd-maker 中央工廠製作,確認無誤後再配送到本課程。本 repo 製作類技能已停用(`image-to-jbd-page`、`prompt-to-jbd-page`、`self-study-teaching-deck`、`view-from-text`、`-v2`、`-v3`:加 `DISABLED.md` 並在 `SKILL.md` 的 `description` 標示,未刪檔);`AGENTS.md` §5.11 與 `README.md` 改寫為新流程;檢查腳本(`check_slides.py`、`slides-to-html`、`build_docs.py`)照舊使用。`.github/workflows/v3-portability.yml` 仍引用 `view-from-text-v3`,本次未改,是否移除待老師決定。`textbook-lecture-notes`、`diagram-design`、`page-to-teaching-diagram`、`slides-to-four-panel-comics` 本次未動。

- 2026-11-05 — HW 01 截止由 2026-11-09 23:59 延後一週至 2026-11-16 23:59（台北時間）。已改 `assignments/hw01/README.md`（頁首註記）、`assignments/labtube-import/assignments_hw01.json`（`due_at` 與說明文字，由 `build_labtube_import.py` 重新產生）、`schedule.md`、`syllabus.md`、`CHANGELOG.md`。評分標準未改。HW 02（第 8→11 週）、HW 03（第 12→15 週）不是依 HW 01 的確切日期往後推，故週次維持不變。

- 2026-11-03 — HW 01 評分標準允許級距之間的整數（新 PR、不合併）：推導正確性可給 0–40、實驗與圖表可給 0–35、重現性可給 0–25 的任何整數。表內優／可／待加強（40／28／10、35／25／10）改為參考點；作品落在兩個等級描述之間時給中間整數（例如實驗與圖表介於優與可之間可給 30）。等級描述與滿分未改。重現性公式未改：四捨五入( (環境與追溯 + 提交紀錄 + AI 四欄完成比例) ÷ 3 × 25 )，0.5 進位。環境與追溯、提交紀錄仍為優 1／差一點 0.5／不足 0，AI 四欄仍為完成比例。完全沒繳交該面向仍為 0。`assignments/hw01/README.md` 與 LabTube 匯入檔同步。其他作業的標準三級配分未改。

- 2026-10-31 — 依老師要求,JianBauDau 播放器下載連結改為 1.0.5(`ndhuccc/IDL115` 的 `player-v1.0.5`,已確認兩個安裝檔可下載):`scripts/build_docs.py` 的 `PLAYER_URL`、投影片下載頁顯示版本與 `slides/FORMATS.md` 同步更新。
- 2026-10-31 — 依老師要求,JianBauDau 播放器下載連結改為 1.0.4(`ndhuccc/IDL115` 的 `player-v1.0.4`,已確認兩個安裝檔可下載):`scripts/build_docs.py` 的 `PLAYER_URL`、投影片下載頁顯示版本與 `slides/FORMATS.md` 同步更新。
- 2026-10-30 — 老師回報 KP10 簡報從缺。查明原生檔存在，但 metadata.title 的英文標題含半形直線，網站下載頁未跳脫該字元，導致 Markdown 表格多出欄位並丟棄下載連結。只修正 KP10 英文標題及建頁來源為破折號，保留全部 nodes／steps；重建網站並驗證 KP10 列含四個下載連結。


- 2026-10-30 22:04 — 老師核准「將第二章的簡報推送到github」：更新第二章 KP01–KP09 為 self-study-teaching-deck 導學版（頁數依序 34、41、40、35、38、45、44、54、45），KP10 為先前指定的圖解版（45 頁），中英文各 421 個內容頁；每頁三拍、每拍自學導讀，題目後接解析。原生檔保存於 slides/，第二週進度表補齊簡報連結；可重製來源、提示詞、證據表與數值／畫面檢查紀錄保存於 .agents/skills/self-study-teaching-deck/examples/lec02-kp01-10/。網站沿用既有自動轉 HTML 流程，不提交離線 HTML 與審閱 ZIP。講義與全章地圖未更動。

- 2026-10-30 — 依老師要求調整網站「投影片下載」頁:(1) 每份簡報同時提供 HTML 與 JBD(`.jbd.json`,`<a download>`)連結,網站改為發佈第一層的 `.jbd.json`(原先有 HTML 就不發佈);(2) 頁首固定附 JianBauDau 播放器 1.0.3 下載連結;(3) KP 標題中英並呈,英文標題取自各份 `-en.jbd.json` 的標題(沒有英文版簡報的列仍只有中文)。修改 `scripts/build_docs.py` 與 `slides/FORMATS.md`。本機建置無 ERROR(本機沒有 Node.js,HTML 欄要等 deploy-site 發佈後才會出現)。
- 2026-10-30 20:03 — 新增試行技能 `.agents/skills/self-study-teaching-deck/`(以學生自學為核心;圖解版與導學版兩種風格;覆蓋完整度與風格檢查工具;範例為第 2 週 KP07,含輸入講義快照)。原 `page-to-teaching-diagram` 未動,技能是否取代待老師看過範例後決定。
- 2026-10-30 18:53 — 老師說「接著做第3週」:先說明 page-to-teaching-diagram(預設)與 view-from-text-v3 的差別,老師選預設;範圍 KP00–KP16 全部、沿用第2週設定(大學生、15 分鐘/單元、中英各一份),舊檔做完直接取代並推送。34 份簡報已取代/新增並推送(KP01–KP08 先推,其餘隨後);`check_slides.py` 無 FAIL,預覽無溢出,品質檢查無 FAIL。注意:KP15 的隨機實驗(100 次零損失比例)與 KP16 的多項式實驗(15/15/2000 筆)以講義所載數字呈現,未在本次重算(依賴講義的隨機種子);其餘數字皆重算。各單元的圖解提示詞未事先寫成檔;講者備註少數步驟自動補上;尚未檢視線上網站與轉出的 HTML。
- 2026-10-30 18:23 — 老師說「用第二週講義內容做第二週簡報」:先說明 page-to-teaching-diagram(預設)與 view-from-text-v3 的差別,老師選預設;範圍 KP00–KP10 全部、沿用第1週設定(大學生、15 分鐘/單元、中英各一份),舊檔做完直接取代並推送。22 份簡報已取代/新增並推送;`check_slides.py` 無 FAIL,預覽無溢出,品質檢查無 FAIL(仍有「活潑效果」類警告,與第1週相同)。注意:各單元的圖解提示詞未事先寫成檔;講者備註在少數步驟以頁面新出現的文字自動補上,可再潤飾;尚未檢視線上網站與轉出的 HTML。
- 2026-10-30 17:55 — 老師決定:製作簡報預設用 `page-to-teaching-diagram`,指定時才用 `view-from-text-v3`,且要求做簡報時先說明差別並問是否採用預設。已寫入 `AGENTS.md` §5.11。
- 2026-10-30 17:49 — 老師說「重做KP00全章地圖」後說「推送」:第1週 KP00 全章地圖簡報重做為 6 頁(中英各一份)並取代舊檔;`lec01_kit.py` 新增 `link()` 原生連接線(KP01–KP10 重建結果不變)。`check_slides.py` 無 FAIL,預覽溢出 0。第1週 KP00–KP10 簡報至此全部依新版流程完成。未完成:尚未檢視線上網站與轉出的 HTML;品質檢查仍有「活潑效果」類警告(與 KP02–KP10 相同)。
- 2026-10-30 13:20 — 老師說「推送」:第1週 KP02–KP10 簡報(中英各一份,共 18 份)依新版流程重做並取代 `slides/` 舊版中文檔、新增 `-en`;建頁腳本 `lec01_kit.py`(合併新版輔助函式、KaTeX 符號後處理)、`build_kp.py`、`lec01_kpNN_{nums,pages}.py` 與頁面清單存於 `.agents/skills/view-from-text-v3/examples/`。`check_slides.py` 無 FAIL(KP06 的「疑似學號」警告為機率小數,非個資),預覽溢出 0,KP01/KP06 以新腳本重建與已提交檔位元相同。未完成:KP00 全章地圖仍為舊版;KP02–KP10 的圖解提示詞未事先寫檔;尚未檢視線上網站與轉出的 HTML。
- 2026-10-30 09:55 — 老師說「推送」並要求繼續做其他 KP:第1週 KP01 簡報依新版流程(page-to-teaching-diagram 品質門檻 + prompt-to-jbd-page 課堂簡報流程)重做為 9 頁示意圖(中英各一份),取代舊版 `lec01-kp01-*.jbd.json`,新增英文版。數字由程式重算並 assert;稽核 `check_deck_quality.py` 與 `check_slides.py` 無 FAIL,預覽溢出 0。其餘 KP02–KP10 依序重做中(舊版仍在 `slides/`,尚未取代)。

- 2026-10-30 — HW 01 重現性改為比例計分（PR #16 已合併後的後續，新 PR、不合併）：三項各 0–1（環境與追溯、提交紀錄：優 1／差一點 0.5／不足 0；AI commit 四欄 = 四欄齊全且對得上的 commit 數 ÷ 有 AI 協助的 commit 數；聲明未使用且訊息未顯示使用則為 1；顯示有使用但無法辨認或完全沒寫四欄則為 0）。重現性 = 四捨五入(三項平均 × 25)，0–25 的整數。例：(1 + 1 + 16/17) / 3 × 25 ≈ 24.5 → 25。取代同日較早的 25／18／5 組合規則。推導正確性、實驗與圖表的固定分數未改。`check_assignments.py` 放行寫明此算法的重現性，其他面向仍須為標準三級點數。LabTube 匯入檔重新產生。

- 2026-10-30 — HW 01 重現性組合規則修訂（PR #15 已合併後的後續，新 PR、不合併）：三項（環境與追溯、提交紀錄、AI commit 四欄）都是優給 25；恰有一項低於優（差一點或不足都算）給 18；兩項或以上低於優給 5。單項「待加強」不再直接給 5。各項描述保留，18 分欄同時列出差一點與不足，5 分欄只寫兩項以上低於優。頁面 2026-10-29 更新註記補上 2026-10-30 修訂。LabTube 匯入檔重新產生。配分 40／35／25 未改。

- 2026-10-29 — HW 01 重現性評分標準更新（老師要求修已發布的 Rubric，以 PR 送出、不合併）：`assignments/hw01/README.md` 的重現性仍為 25／18／5，描述改為同時評環境與追溯、提交紀錄（多次有意義的逐步 commit，不是單一次大量 commit）、以及有 AI 協助的 commit 是否記錄 `AI-Tool`、`AI-Prompt`、`AI-Reason`、`Human-Judgment`。三項都符合給 25；恰有一項只差一點給 18；任一項不足或兩項以上只差一點給 5。評分者改為同時閱讀 git 提交紀錄。頁面標註 2026-10-29 更新。LabTube 匯入檔由 `build_labtube_import.py` 重新產生。配分 40／35／25 未改。尚未在 LabTube 按「更新已存在的作業」。

- 2026-10-29 — 老師指出第4週後段簡報(KP09 之後)圖形元件遞減、多為文字卡片;依「示意圖為主軸」補強 KP05、KP07、KP09、KP10、KP11、KP12 並推送(中英各一份);技能新增品質門檻第 8 條。KP01–KP04、KP06、KP08 尚未依新標準逐頁檢查。技能修改尚未同步到 course-template、pr-2026-fall。

- 2026-10-29 00:30 — 老師指示:以新做的 24 份第4週簡報(KP01–KP12 各中英一份)替換 GitHub 上供學生下載的簡報並轉出 HTML。已推送(ddfd62f、3d92570):中文覆蓋原檔、英文新增 `-en`;本機 `build_docs.py` 24 份都轉出 HTML,`check_slides.py` 無 FAIL。`schedule.md` 第 4 週列原本就連到這些中文檔名,英文版由建置腳本併入 English 欄,故未改進度表。已告知老師:舊簡報的旁白音檔與 KP02、KP10 先前新增的原生頁被取代(舊版在 git 歷史,可回復或重新加入),待老師決定是否補回。尚未檢視線上網站。

- 2026-10-27 21:55 — 老師說「開始KP03……本次任務不須向我確認」(僅限 KP03;KP02 已由老師延後):第 6 週 KP03「卷積層三階段」講義(`lectures/lec06-kp03-conv-layer-three-stages.md`,中英對照、大學部,經三輪冷讀通過)、三張 Matplotlib 圖與產圖程式(`assets/figures/lec06-kp03-*`、`assets/figures/src/lec06-kp03-figures.py`)、以 view-from-text-v3 製作的中英文簡報各 13 頁(主線 11 頁、延伸 2 頁;`slides/lec06-kp03-conv-layer-three-stages.jbd.json`、`-en.jbd.json`)一併提交。講義只加上簡報下載連結;`schedule.md` 第 6 週列依 KP01、KP03、KP04 順序加入 KP03 講義與簡報,`mkdocs.yml` 選單由 `sync_nav.py` 加入 KP03。符號決定:中文頁面寫 $\mathrm{ReLU}$(數學式),中文講者備註與替代文字寫「線性整流函數」,中文不用 CNN 縮寫,一律寫「卷積神經網路」。沿用 KP01/KP04 的決定:`[補充]` 內容以「補充/Added」小標籤標示、練習放延伸頁且只給提示、頁面只放重算過的數值。待辦:KP04 練習 2 的核符號 $H$ 宜改為 $K_h$,與 KP03 一致。下一步:KP05。
- 2026-10-27 20:19 — 老師說「發佈 KP01」:第 6 週 KP01「攤平與局部掃描」講義(`lectures/lec06-kp01-cnn-vs-flatten-mlp.md`,中英對照、大學部)、四張 Matplotlib 圖與產圖程式(`assets/figures/lec06-kp01-*`、`assets/figures/src/lec06-kp01-figures.py`)、以 view-from-text-v3 製作的中英文簡報各 13 頁(主線 11 頁、延伸 2 頁;`slides/lec06-kp01-cnn-vs-flatten-mlp.jbd.json`、`-en.jbd.json`)一併提交。講義只加上簡報下載連結;`schedule.md` 第 6 週列加入 KP01 講義與簡報,`mkdocs.yml` 選單由 `sync_nav.py` 加入 KP01。沿用 KP04 的決定:`[補充]` 內容以「補充/Added」小標籤標示、練習放延伸頁且只給提示、頁面只放重算過的數值。下一步:KP03,接著 KP05。
- 2026-10-27 16:45 — v3 課程路徑修正最終驗證完成：本課 12 項回歸測試與 Shell 語法檢查全部通過（https://github.com/ndhuccc/idl-2026-fall/actions/runs/40475460437）；PR 同版 12 項亦通過（https://github.com/ndhuccc/pr-2026-fall/actions/runs/40475501465）。保留既有第6週 KP04 教材、進度表及中英同檔／Matplotlib 配圖政策；修正其範例固定機器路徑。測試涵蓋課程／章節切換、含空格路徑、搬移覆寫、講義結構、配圖保留及 dry-run 無寫入。實際教材發布與瀏覽器驗收未執行；網站自動建置仍由既有流程處理。本次紀錄只補驗證證據，程式版本未改。

- 2026-10-27 16:42 — 完成 view-from-text-v3 課程路徑整合：預設跟隨本課工具位置，支援 --repo／COURSE_REPO、明確章節與本課課名；保留 LEC／SKILLS_DIR 舊腳本相容性。發布自動判別中英同檔／分檔；中英同檔保留核准配圖，無須建立 lectures/en/。跨課同步與日誌須明確指定，dry-run 只讀。新增 12 項路徑、講義結構與預覽測試；PR 初版 10 項與 Shell 語法已通過（https://github.com/ndhuccc/pr-2026-fall/actions/runs/40474873911），本次最終版本待 Actions 查核。IDL 同時新增的第6週 KP04 教材及紀錄保留，僅修正其範例的機器固定路徑。Codex 雲端執行環境無法啟動，未在此執行 Python、瀏覽器或教材發布。

- 2026-10-27 16:27 — 老師說「發佈 KP04」:第 6 週 KP04「離散卷積與互相關」講義(`lectures/lec06-kp04-discrete-conv-cross-correlation.md`,中英對照、大學部)、三張 Matplotlib 圖與產圖程式(`assets/figures/lec06-kp04-*`、`assets/figures/src/lec06-kp04-figures.py`)、以 view-from-text-v3 製作的中英文簡報各 14 頁(主線 12 頁、延伸 2 頁;`slides/lec06-kp04-discrete-conv-cross-correlation.jbd.json`、`-en.jbd.json`)一併提交。講義只加上簡報下載連結;`schedule.md` 第 6 週列加入 KP04 講義與簡報,`mkdocs.yml` 選單由 `sync_nav.py` 加入第 6 週。老師今天的決定:講義 `[補充]` 內容在簡報上以小標籤「補充/Added」標示;練習放在延伸頁、只給提示(頁面與講者備註都不放答案);沿用講義的 Matplotlib 圖;全章地圖 lec06-kp00 與 KP03 銜接句之後再做。IDL 的 view-from-text-v3 技能副本改為相對路徑、`lec06` 前綴、IDL 課名與大學部程度(另一次提交;pr 母版未動)。下一步:第 6 週 KP01–KP03、KP05–KP10(KP02、KP10 為自主學習)與全章地圖。
- 2026-10-24 07:49 — 依老師指示,網站的簡報下載只提供 HTML:`scripts/build_docs.py` 不再把 `.jbd.json` 發佈到網站(來源檔仍在 Repo)、下載頁移除 JSON 欄與 JianBauDau 播放器連結,進度表與講義指向 `slides/…jbd.json` 的連結改指向同名 HTML;僅在某份簡報沒有網頁版(轉換失敗或缺少 Node.js)時才退回提供 JSON 與播放器連結。網站體積隨之縮小(idl 約 713→361 MB、pr 約 637→390 MB)。三個課程 Repo 相同。
- 2026-10-24 — 投影片下載頁改為以 HTML 網頁版為主:新增專案技能 `.agents/skills/slides-to-html/`(JianBauDau JSON 轉單檔離線 HTML,公式用 KaTeX 預先排版、圖片音檔內嵌),`scripts/build_docs.py` 在建置時自動轉換 `slides/` 第一層的 `.jbd.json` 並把 HTML 列在下載頁(JSON 與播放器連結保留為選用);`deploy-site.yml` 新增 Node 20 與 `npm ci` 步驟、`.gitignore` 排除 `node_modules/`。HTML 不提交進 Git,只存在網站。三個課程 Repo 相同。
- 2026-10-22 — lec03 KP09、KP10、KP11 簡報依 view-from-text 重做(不畫漫畫,大學生程度,CLARITY 規則):各 21、16、22 頁,稽核 FAIL 0,預覽無溢出。頁數超過「每單元 6 頁」準則,原因是每個玩具算例逐步代入、圖與練習各獨立成頁。舊簡報內嵌的旁白隨舊頁面移除,新簡報沒有音檔;老師指示旁白與講稿不必重錄。待辦:老師在 JianBauDau 逐頁確認排版。
- 2026-10-22 — 老師指定第3週 KP09 也列為自主學習(與 KP12–KP15 同做法):`schedule.md` 備註欄更新課堂講授範圍,`lec03-kp09` 講義開頭加標註。
- 2026-10-22 — 老師指定第3週 KP12–KP15 為自主學習:`schedule.md` 第3週備註欄註明課堂講授範圍為 KP01–KP11 與 KP16,四份講義開頭加「自主學習」標註(沿用第10週以備註欄標示的做法)。本週講義原無「建議時間」分鐘數,故無總分鐘數需調整。
- 2026-10-22 — lec03 KP11 簡報補完整 RMSProp 更新式:在第 1 頁(漫畫)後插入新第 2 頁(6 頁);新頁只有講者備註,**尚未配音**(待以 ElevenLabs CCC Jacky 補,講稿見專案檔 idl-lec03-kp11/p002-narration-script.txt);其他頁旁白與頁面對齊未動。
- 2026-10-22 — 第4章旁白匯入後續驗證：以現行 PlayerApp 的本機瀏覽器測試介面抽查 KP00 與最大檔 KP08，確認旁白可播放、時間前進、換頁停止並清除前頁音源，以及顯示逐字稿；Windows 執行檔與人工逐頁聽校未執行。本機網站建置成功。內容稽核另發現匯入前已存在的 4 項 FAIL：KP00 第4頁英文副標辨識、KP06 一張及 KP12 兩張講義圖資名稱對應；前後一致，未改動原教材。完整證據見教授助理範本 `workspace/logs/2026-10-22-idl-lec04-audio/task-record.md`。

- 2026-10-22 — 依老師指定的 Edge TTS 音檔，將 lec04 KP00–KP12 共 158 頁的 MP3 與逐字稿匯入既有 13 份 `slides/lec04-*.jbd.json`，使用播放器原生 `step.narration` 欄位內嵌音訊。總長 8626.32 秒（約 2 小時 24 分鐘），每份約 2.2–8.1 MiB。已核對來源版本、頁面 ID、鏡頭、音檔與講稿雜湊，完整解碼全部 MP3；13 份通過現行簡報島播放器讀檔引擎及播放頁序檢查（零警告）。原文字、圖片、版面、頁序、動畫及講者備註保留。匯入前備份與報告在教授助理範本忽略追蹤的 `workspace/logs/2026-10-22-idl-lec04-audio/`。人工逐頁聽校與 Windows 執行檔試播尚未執行；本次僅本機匯入，未同步或發布。

- 2026-10-22 — lec03 KP00–KP16 共 106 頁旁白(ElevenLabs eleven_v4、CCC Jacky)以 `step.narration` 內嵌 17 份 `slides/lec03-*.jbd.json`,每份約 3–18 MB;音檔與逐字稿已逐頁核對與簡報內容一致。KP09 最後一個停點指向空白區域,未配音。待辦:人工聽校;KP13 第 6 頁圖疑貼成 KP11 Adam 漫畫、KP14 第 3 頁圖與第 2 頁重複。

- 2026-10-21 — 第4週縮減批次 C(KP11 講義)與 D(簡報 KP00–KP12)完成:簡報改為 12 份加全章地圖,頁數 KP00 6、KP04 11、KP08 19、KP11 14,其餘不變。**待辦**:批次 E 漫畫(檔名與文字仍是舊內容,含「KP【待改nn】」標記)、重做下載 zip、學生公告草稿。
- 2026-10-21 — 第4週縮減(批次 A+B,講義與結構):老師要求刪除過於理論的單元;依確認的方案刪除舊 KP03、06、07、10、14(輸入雜訊,權重衰減併入新 KP08)、16,改號為 KP01–KP12(約 150 分鐘)。講義已改寫、`schedule.md` 已更新、網站建置無警告。**待辦**:批次 C 進一步縮減講義、批次 D 簡報(12 份加 KP00,內文仍有「KP【待改nn】」標記與舊內容)、批次 E 漫畫與下載 zip、學生公告草稿。
- 2026-10-21 — lec04 KP00 全章地圖重做並寫回 `slides/`(8 頁):三個問題與符號、五個階段總覽、每階段一頁、全章一句話。講者備註老師決定保留。至此 lec04 KP00–KP18 簡報都已依 CLARITY.md 重做。
- 2026-10-20 — lec04 KP06–KP18 簡報依 CLARITY.md 重做並寫回 `slides/`(老師決定:不放全章回顧頁、保留講義沒有的新例子與 KP07 證明頁、KP10 的 ℛ 改稱「測試集」、順便修正 KP08/KP09 講義的四捨五入)。KP01–KP18 共約 235 頁,上課時間分配待老師決定。講者備註會公開,老師尚未明確確認。KP00 全章地圖未重做。圖的繪製程式在 `/mnt/project-files/lec04-remake/build/`(figs_kpNN.py)。
- 2026-10-20 — lec04 KP01–KP05 簡報依 `.agents/skills/view-from-text/CLARITY.md` 重做並寫回 `slides/`(老師同意):9、9、11、9、9 頁共 47 頁,超過原「精簡 3–4 頁、12.5 分鐘/KP」設定,時間分配待老師決定。KP03 依老師要求補相關係數 ρ 頁。KP01 多項式表的數字來自程式執行並已標註;KP01 的 98.5% 在簡報改寫為約 98%(手算近似)。圖的繪製程式 `assets/figures/src/lec04-slide-figures.py`;KP06 以後尚未依新原則重做。
- 2026-10-20 — 新增 KP01–KP18 漫畫英文版(精簡文字、字體稍小)存於 `assets/comics-en/`;含英文漫畫的簡報檔暫存共用資料夾。
- 2026-10-20 — 技能 `slides-to-four-panel-comics` 再補「每格用白話讀得懂」六條原則(含「公式先定義再代數字」;先交代情境、符號首次出現附白話、一格一個因果、同色同義、圖加一句說明、刪去需額外前提或未計算的說法),並同步 `references/comic-prompt.md`。依老師對 KP02 漫畫 3 的回饋重畫;KP01 至 KP18 的漫畫圖放在 `assets/comics/`(程式繪製,非 AI 生圖;含漫畫的簡報檔暫存共用資料夾,JianBauDau 匯入播放尚未驗證)。
- 2026-10-20 — 更新技能 `.agents/skills/slides-to-four-panel-comics/`:依老師對 lec04 KP01 漫畫的回饋,新增「要呈現實驗過程而非只放結論」原則(設定、各量如何打分、完整結果表、結論;數字須與講義一致),以及沒有生圖工具時用程式繪製並如實告知的作法。

- 2026-10-20 — 第 4 週講義與簡報(草稿 PR,待老師驗收):依老師指示把原第 5 週的正則化內容放進第 4 週。來源 CCC-LNS `IDL_115/Ch05-regularization-overfitting`(讀取 2026-10-20),重新撰寫為 lec04 KP01–KP18(中英對照、大學生程度)+ 全章地圖 `slides/lec04-kp00-chapter-map.jbd.json`;每個 KP 2–3 張圖(淺色 PNG 給講義、深色 SVG 給簡報)。schedule.md 第 4 週改列實際講義;第 5 週列保留原標題(日期不動,內容已併入第 4 週,待老師決定第 5 週怎麼安排)。決定:程度大學生、18 KP × 12.5 分鐘 = 225 分鐘(比第 3 週的 200 分鐘多);每 KP 4 頁,audit 的 T1(約 16 分鐘)警告未處理。來源更正都寫在各講義「來源更正與取捨」(如 MSE 三角形標示、SURE 方向、多項式次數、L1 軟閾值條件、dropout 保留機率、Bagging 共變異數)。`[補充]` 標示的內容與 KP17 的 PyTorch 程式片段未實際執行(環境沒有 PyTorch)。JianBauDau 內的逐頁版面與 PDF 匯出尚未由老師確認;簡報講者備註會公開。

- 2026-10-17 — 清理過時待辦與殘留檔案:(1) 更正「每週講義與投影片」待辦,補上第 2 週(lec02 KP01–KP10)亦已完成;(2) HW 待辦拆分——HW 01 已於 2026-10-17 完成正式 `assignments/hw01/README.md` 並發布,改記為完成,只留 HW 02–03 的日期與內容待定;(3) 刪除 `assignments/hw01/README.draft.md`——該檔是 2026-10-13「HW 01 暫時從網站導覽拿掉」時把 `README.md` 改名保留的範本示範版(見下方該日紀錄),現已有正式 `README.md` 且 `mkdocs.yml` 的 `exclude_docs` 已移除,此檔已無用途,且 `.md` 會被 `build_docs.py` 複製到公開網站(內容含「老師用,發佈前整段刪除」的內部說明),故移除;刪除前版本可由 Git 歷史取回。

- 2026-10-17 — 由 HW01 正式 README 產生 LabTube 匯入檔:新增 `assignments/labtube-import/assignments_hw01.json`(`build_labtube_import.py hw01 --course IDL115`,1 份作業、10 段說明;標題「Backpropagation:兩層與三層 MLP 的函數逼近與雙螺旋分類」、單元「反向傳播與梯度下降」、`opens 2026-10-19`／`due 2026-11-09`、`rubric_url` 指課程網站)。`check_assignments.py` **FAIL 0 / WARN 0**。另:稍早工作區曾出現一個未追蹤的 `assignments/hw01/hw01_published_labtube_import.json`(位置不符慣例、缺 `course` 欄位、且其來源 README 當時尚不存在),已不採用,改以本次由 README 重新產生的檔案為準。此檔不會進公開網站(`build_docs.py` 只複製 .md/.html/.pdf/圖片,不含 .json)。尚未匯入 LabTube;匯入由老師在 LabTube 端確認。

- 2026-10-16 — 依老師提供的 `slides-to-four-panel-comics-v1.1-jpeg.zip` 更新技能 `.agents/skills/slides-to-four-panel-comics/`:新增 §2A「準備精簡的內嵌圖片」(新插入的漫畫預設存成 JPEG,品質 90、寬度上限 1920、4:4:4、不放大不裁切;需保真或透明時改用 PNG 或原始位元組,每張可個別指定),`scripts/insert_jbd_comics.py` 新增 `--image-format`、`--jpeg-quality`、`--max-width` 與每項 `image_format`、`jpeg_quality`、`max_width`,並回報原始與內嵌位元組數;只壓縮新插入的漫畫,不動既有圖片與原簡報。我用 idl-2026-fall 的簡報與合成圖做過冒煙測試(可執行、結構驗證通過);實際漫畫的可讀性仍須目視確認。三個倉庫相同。
- 2026-10-16 — 講義標題格式再統一:所有講義(含導論與整份課堂講義)一律「KPNN 標題」,每週編號從 KP01 起依進度表順序遞增;`scripts/sync_nav.py` 的 `check_titles` 同步擴大為檢查所有講義與週內編號。pr-2026-fall:第 1 週導論改為 KP01;第 2 週不再區分「正課」與「自主學習」,九份講義編為 KP01–KP09 並依內容拆成三列(貝氏決策與線性分類器 KP01–KP02、機率密度估計 KP03–KP06、單純貝氏最近鄰居與貝氏網路 KP07–KP09),各列附講義與簡報連結;原「選讀,不列入考試範圍」的備註隨之移除(考試範圍需另行確認)。course-template 的 lec01 連結文字改為「KP01 課程介紹與環境設定」。AGENTS.md §5.12 第 1、6 項更新,三個倉庫相同。
- 2026-10-16 — 建置腳本自動檢查講義標題格式:`scripts/sync_nav.py` 新增 `check_titles`,每次建置(`build_docs.py` 會呼叫它)檢查選單用的講義標題——知識點講義須為「KPNN 標題」且編號與檔名一致、不得有「(試做)」等標註、不得附英文括號、須列入 schedule.md(否則落到「其他」);有問題只顯示「[警告] 講義標題格式」,加 `--strict` 才以非 0 結束。AGENTS.md §5.12 第 6 項補上說明。course-template 的 `lectures/lec01.md` 尚未列入進度表,會出現一則警告(範本狀態,課程設定後消失)。三個倉庫相同。
- 2026-10-16 — 統一各課程左側選單的講義標題格式:知識點講義一律 `KPNN 標題`(KP 加兩位數編號、一個半形空格、中文短標題,不用冒號、不加「(試做)」等標註、不附英文);規則寫入三個倉庫 `AGENTS.md` §5.12 第 6 項。pr-2026-fall 的 `schedule.md` 第 3 週 KP01–KP18 連結文字依此改寫(原本混用「KP01：」與「KP02 」),idl-2026-fall 原本即符合。
- 2026-10-16 — 依老師要求把「週次進度表跟著實際製作的講義內容更新配置」寫進標準工作規範:`AGENTS.md` 新增 §5.12(依實際講義拆列並概括主題、每列列出存在的講義與簡報連結、備註寫知識點範圍、未列入進度表的講義會落到選單「其他」、不自行改週次日期、驗證與記錄),§5.1、§5.11 的同步步驟指向 §5.12,§9 檢查清單新增一項。pr-2026-fall、course-template、idl-2026-fall 三個倉庫的 `AGENTS.md` 相同。
- 2026-10-16 — 新增技能 `.agents/skills/slides-to-four-panel-comics/`(讀簡報、擷取每個核心概念、為每個概念產生一張 16:9 的 2×2 四格漫畫並插入簡報;含 `SKILL.md`、`references/jbd-format.md`、`scripts/insert_jbd_comics.py` 等);三個倉庫(idl-2026-fall、pr-2026-fall、course-template)內容相同。
- 2026-10-14 — 第二章 KP01–KP10 驗收通過並已推送(commit c35b244)。新增全章地圖 `slides/lec02-kp00-chapter-map.jbd.json`(1 頁,十個 KP 蛇行排列,公式用 LaTeX),本機版尚未推送。技能 `audit_deck.py` 新增 G3(公式須用 LaTeX、不得用 Unicode 近似字元),已同步到 course-template 與 pr-2026-fall;第 2 章 KP01–KP10 簡報仍有 Unicode 公式,老師決定這個單元先不改。

- 2026-10-14 — 第二章 KP08–KP10 本機版(尚未同步雲端):老師驗收 KP05–KP07 後接續製作。KP08 ADALINE 與邏輯回歸(OR 手算 LMS、牛頓法一步)、KP09 RBF 與 SOM(XOR 的 RBF 解、SOM 一步更新)、KP10 萬有逼近定理(階梯法逼近 sin 2πx、誤差≈π/N)。講義與簡報(各 4 頁)已通過稽核。來源更正:牛頓更新應為加號且對數似然是凹的;SOM 鄰域逐漸縮小而非每步對半;RBF XOR 例需偏置;UAT 對 ReLU 的補充。第二章章節地圖 `lec02-kp00-chapter-map` 待做。

- 2026-10-14 — 第二章 KP05–KP07 本機版(尚未同步雲端):老師驗收 KP02–KP04 後接續製作。KP05 多層網路與非線性(2-2-1 XOR 網路、全線性坍縮)、KP06 活化函數(13 種分四族、softmax 手算、ReLU 家族)、KP07 損失函數(MSE/MAE/Huber、交叉熵/KL、hinge)。講義與簡報(各 4 頁)已通過稽核。來源更正:hinge 為零條件是 y·f≥m(來源寫 |f|≥m)。KP05 的 xor-network 圖在簡報改用原生節點與連線,稽核以 --exclude-fig 排除(待老師確認)。KP08–KP10 與 kp00 章節地圖待做。

- 2026-10-14 — 第二章 KP02–KP04 本機版(尚未同步雲端):老師驗收 KP01 後接續製作。KP02 猜錯才改權重(OR 從全 0 的 5 次更新得 (1,1,−1))、KP03 ±1 標籤的更新(代數四種組合與幾何法向量/距離兩路得 2ηyx,η=½ 軌跡與 KP02 相同)、KP04 單層限制(引用第 1 章 KP08 的 XOR 證明,不重證;實跑每輪更新 3,3,4,4… 永不歸零、格點搜尋最多對 3/4、兩條零誤差邊界對新點判斷相反)。講義三份 audit_lecture FAIL 0(KP04 的 L10 警告只來自照錄的來源自我檢核題);簡報 4+3+3 頁,audit_deck FAIL 0,預覽溢出 0,check_slides 只有講者備註公開提醒;新增圖 4 張與程式 `assets/figures/src/lec02-kp0204-figures.py`。來源更正:幾何路徑的損失只對錯分點求和、兩條路差一個係數(併進學習率)、Minsky/Papert「單獨造成寒冬」依第 1 章 KP08 改為過度簡化。待老師驗收後做 KP05–KP07。

- 2026-10-14 — 第二章(感知器與多層感知器)開工,來源 CCC-LNS `IDL_115/Ch02-perceptron-mlp`(2026-10-14 讀取)。老師確認:大學生、全章3小時(淨150分鐘)、10個KP、每KP15分鐘,中英對照,沿用第1章檔名與格式(`lec02-kpNN-<代號>`、`kp00` 全章地圖);重複處理:第1章 KP08 已講過 M-P 邏輯單元、XOR 四條不等式與 Perceptron/ADALINE 單點更新比較,第2章只引用不重證。**先前誤把這章做在 pr-2026-fall,已還原(55701af),成果備份後搬來這裡重做。** 試做 KP01(本機版,尚未同步雲端):講義 `lectures/lec02-kp01-biological-neuron-and-mp-unit.md`(audit_lecture FAIL 0/WARN 0)、簡報 4 頁(audit_deck FAIL 0/WARN 0,約14分鐘,預覽溢出0,check_slides 只有講者備註公開提醒)、圖 3 張與程式 `assets/figures/src/lec02-kp01-figures.py`。來源更正:NOT 閘改用負權重 `[補充]`;M-P「等權固定」與式(1)可學權重的矛盾已說明;互動示範 $z>\theta$ 與式(1)統一為 $s\ge0$。自第2章起預定的更正:Logistic 牛頓更新式來源寫減號應為加號、hinge 損失為 0 的條件應是 $yf\ge m$、SOM 鄰域分段縮小、RBF 中心為手選。待老師驗收 KP01 後再做 KP02–KP10 與全章地圖。

- 2026-10-14 — 第一週講義粗體標記修正：檢查KP01–KP10，CommonMark發現KP05–KP10共42段標籤因冒號放在粗體標記內且緊接文字而未解析。比照KP01–KP04，將六份講義的標籤冒號移到粗體標記外，共正規化48段（含六處原已可解析的來源標籤）；移除格式星號後的正文逐字相同，公式與數值未更動。十份講義的248段粗體均經CommonMark與本機網站HTML核對，殘留雙星號0；GitHub Markdown預覽確認KP05的25段全數解析，瀏覽器確認字重700。網站建置成功，本次同步六份講義與本紀錄。

- 2026-10-14 — KP05–KP10標題與KP07公式修正同步完成：修正版本ea8b8c91d323c36554cbad3b4323bb3a37f6f071，課程網站更新工作38552367531成功。八個修正檔案已從GitHub讀回核對，六個講義頁各只有一個中英對照主標題，線上MathJax設定與產生程式一致。線上瀏覽器確認KP07的68個公式正常，未定義命令、公式錯誤與頁面錯誤0，boldsymbol的beta/mu/varepsilon均呈粗體。

- 2026-10-14 — 依老師要求統一KP05–KP10講義標題：比照KP01–KP04，改為單一「第1週 KPnn：中文（English）」標題。KP07的boldsymbol渲染問題已在線上瀏覽器重現；MathJax將命令顯示成紅色未定義文字，公式本身不需改寫。已先說明共用設定修改原因，再於scripts/build_docs.py的MathJax設定明確載入[tex]/boldsymbol並啟用boldsymbol套件；頁面重排改在MathJax初始化完成後執行，修正延遲載入時clearCache過早執行的錯誤。本機網站建置成功，10份講義標題格式一致；瀏覽器確認KP07的68個公式均顯示，每式僅一個主要輸出，未定義命令、公式錯誤及頁面錯誤0，beta/mu/varepsilon粗體探測通過。繁體中文/英文內容、係數與數學符號保持原意，推送後再以實際網站渲染核對。

- 2026-10-14 — 第一章全部最新版已推送：教材版本c0dc909c6af29ab2cbfc6b5f25b2889b4c9b0902，雲端84個第一章教材/連結檔案物件與本機已儲存版本一致，課程網站更新工作38548052212成功。接續依老師要求，KP05–KP10講義標題移除「補充講義」，英文 supplement 改為 lecture；本文的補充例子來源標記保留。這次名稱調整同步六份講義與本紀錄，簡報內容保持老師指定的最新版。

- 2026-10-14 — 第一章全部KP最新版同步：老師將範圍擴大為KP01–KP10的最新版講義與簡報，並要求接續未完成的推送。採用老師目前本機的KP02–KP10簡報（保留新增漫畫圖片、放大鏡頭及文字/連線編輯），KP01沿用既有最新版；新增KP08–KP10講義、全章地圖、9組PNG/SVG與可重現圖程式，連同第1週連結、導覽與進度紀錄同批同步。11份第一章JSON的發布格式檢查FAIL0，提醒僅已授權公開的講者備註；9份有新編輯的簡報在播放器1.0.1的1280×720與1920×1080逐步檢查，公式、圖片載入與文字框錯誤0。老師的場景外圖片和放大鏡頭保留原版，新增放大步驟未加講者備註，未按技能的固定頁面規則重新排版；因此不把草稿版式稽核宣稱為全數通過。只同步第一章教材與必要連結，兩個技能壓縮檔與其他章教材不納入。

- 2026-10-14 — 第一章KP08–KP10及全章地圖本機版：依已確認大學生、全章3小時、淨150分鐘、每KP15分鐘的中英對照方案，完成3份講義、3份可編輯JianBauDau簡報（4＋4＋3＝11頁）、1頁全章地圖、9組PNG/SVG與可重現圖程式。講義保留來源每KP4題及推導，簡報每KP選1題加提示不標答案，每頁附公開講者備註。KP08以XOR四點分清線性表達限制與Perceptron/ADALINE更新；KP09用受控例比較共享卷積與全連接參數，區分1989早期CNN與1998 LeNet-5、2006兩篇論文及後續架構；KP10用回饋、輸出與評分串接全章。講義稽核三份FAIL0/WARN0，簡報三份FAIL0（N6僅論文DOI/arXiv識別碼）；12頁近似預覽溢出0，播放器1.0.1在1280×720與1920×1080逐頁檢查，裁切/缺失/公式/圖片錯誤0，並依實際畫面保留底部控制列空間。第一週連結與下載頁已本機更新；既有老師編輯的KP02–KP07簡報及技能壓縮檔保留，未覆寫。本批先交本機預覽，尚未同步雲端。

- 2026-10-14 — 第一章KP05–KP07已同步雲端：依老師指示，只儲存並同步該批3份講義、3份簡報、9組PNG/SVG、圖程式及第1週連結/進度。版本4a1e4fe254ef89c9dc9efe17ca93faae1b7ed5f5，課程網站更新工作38534347086成功；3份線上簡報逐檔讀回與該版本位元組一致。本機另有老師編輯的KP02–KP07簡報與兩個技能壓縮檔，均未納入該次同步。

- 2026-10-14 — 第一章KP05–KP07教材本機版：老師要求接續製作後面的知識點，依已確認大學生程度、全章3小時、中英對照與每KP15分鐘精簡配置，完成3份新講義、3份獨立JianBauDau簡報（4＋4＋3＝11頁）、9組PNG/SVG與可重現圖程式。每份講義保留來源4題自我檢核；投影片各選1題附提示、不標答案，且每頁有公開講者備註。KP05區分側資訊與互動獎勵，補充同8點PCA/FDA對比及來源兩步回報；KP06以原參數重算蘋果/黃瓜高斯密度、證據與後驗，明列來源數字錯誤；KP07補充Ridge/Lasso獨立二次例及同共變異數下FA/pPCA雜訊對比，修正JL、EM與KDR年份概括。圖與講義、簡報逐一核對，3份簡報格式稽核FAIL0；11頁近似預覽溢出0，JianBauDau Player 1.0.1於1280×720及1920×1080逐頁檢查，缺失/裁切/公式/圖片錯誤0。保留既有KP01–KP04和老師正在編輯的KP02–KP04簡報；第一週進度表新增本批連結，沒有恢復已移除的舊lec01。先交本機預覽，尚未同步雲端；KP08–KP10待本批驗收後接續。

- 2026-10-14 — 依老師指示移除第1週舊範本講義 lectures/lec01.md，刪除schedule.md的lec01連結，導覽由build_docs.py自動更新；第1週改列KP01–KP04講義，四份簡報及其附圖均保持原內容。網站本機建置成功，舊lec01輸出頁已不存在，doctor FAIL0。僅本次刪除/連結/導覽/進度4檔納入同步雲端；兩個既有技能壓縮檔留本機。

- 2026-10-14 — 第一章KP01–KP04同步完成：教材版本b890a7c，GitHub雲端33檔物件與本機已儲存版本一致，課程網站更新工作38519796229成功。已從線上讀回4份JianBauDau簡報與20個PNG/SVG，逐檔位元組與已同步版本一致；4個講義頁及第1週進度表/下載頁均含正確下載連結。KP01包含老師新增教學圖與步驟，其他章與共用腳本未改。根據範圍只同步第一章教材及相關連結/紀錄；作業期間新出現的 .agents/skills/diagram-design.zip 與 view-from-text.zip 保留本機，未納入本次同步。KP05–KP07仍待本批驗收後製作。

- 2026-10-14 — 老師授權「推送到github」。同步第一章KP01–KP04：4份講義、4份JianBauDau簡報、10組PNG/SVG、2份圖程式及第1週連結/導覽/進度紀錄，共33檔。KP02–KP04共10內容頁；KP01保留老師新增的3張教學圖與3步驟。來源數值/公式/排版查核沿用本批通過結果，新增圖片逐張檢視未含個資；四份簡報格式FAIL0，WARN僅已批准公開的講者備註。登入帳號ndhuccc、課程資料夾Private，本機與既有雲端基準一致；網站先前建置成功。本次以明確檔案清單儲存並同步，其他章與共用腳本未變；雲端與線上下載讀回待完成後再記錄。

- 2026-10-14 — 老師驗收第一章KP01並授權接續KP02–KP04。已完成本批3份大學生程度中英對照講義、3份獨立可編輯JianBauDau簡報（4+3+3＝10內容頁）、7組PNG/SVG及可重現圖程式 assets/figures/src/lec01-kp0204-figures.py。沿用全章3小時、淨150分鐘、每KP15分鐘精簡配置，來源讀取2026-10-14，保留來源數據與所有4題檢核於每份講義，不標練習答案。KP02澄清矩陣方向、p與參數數目、非單位向量投影及仿射映射，完整12點輸出最大16；KP03明示補充b=-5控制，分開有限類別/實數/內部機率，不把無單位分數稱作直徑；KP04依原15點與種子更正m=3群人數3/6/6，原5點距離表重新核算，補充z=x1顯示15樣本落10位置而非刪樣本。講義稽核均FAIL0/WARN0；簡報FAIL0，2/5/6個N6提醒分別為原生/分行等價公式及精簡主線取捨，逐項見本機FINAL-REVIEW-B.md。全部10頁近似預覽溢出0；播放器1.0.1於1280×720與1920×1080逐頁核對，裁切/缺失/公式/圖片錯誤0，嚴格解析46個公式片段；已修正文字框與圖例遮點。原生節點覆蓋KP02矩陣/映射與KP03任務對照，image-only圖稽核的排除僅為工具限制，內容未省略。逐張圖與頁面自讀完成；真實播放器採隱藏獨立設定DOM檢查，未取得原生播放器截圖，觀感與PDF匯出待老師驗收。第1週講義與下載連結已增加；KP01講義、附圖與圖程式8檔雜湊保持一致；KP01簡報於作業期間另有編輯更新（新增3個圖片節點及3個步驟），保留最新本機版，未覆蓋；其他教師教材保留。本機網站建置成功，3份下載JSON與來源檔位元組一致，預覽10頁、3單元切換及備註操作檢查通過；本批交付本機預覽，尚未同步雲端；KP05–KP07待本批驗收再開始。

- 2026-10-14 — 老師確認第一章盤點（大學生、3小時，10個KP，淨授課150分鐘，每KP15分鐘，精簡3–4頁，依序製作），先試做KP01「選模型要有評分標準」。新增 lectures/lec01-kp01-model-selection-framework.md、slides/lec01-kp01-model-selection-framework.jbd.json（4內容頁、1Frame、5Step）與3組PNG/SVG及圖程式 assets/figures/src/lec01-kp01-figures.py。主線依假設/評分/搜尋→來源A/B懲罰算例→泛化限制→完整四選項練習；原4題檢核均保留於講義，不附答案。來源主文與教授備課資料讀取2026-10-14；澄清argmin不是搜尋演算法、低訓練分數不能保證泛化、No Free Lunch平均條件與來源比喻的高/低分矛盾。新增補充為訓練/驗證/測試角色及上述精確條件，引用已核對的作者論文與官方課程資料。兩張講義概念圖在簡報以原生節點重建（流程3節點2Connector；已知/未見資料2卡無保證箭頭），圖內容未省略，影像型O1工具需排除這2個image參照並另作人工核對。講義稽核FAIL0/WARN0；簡報稽核FAIL0，保留2提醒：來源習題選項按要求沿用、2007.10928是文獻識別碼而非待展示數值。近似預覽4頁溢出0；播放器1.0.1在1280×720與1920×1080各測4頁、6停點與1次返回，文字裁切/缺失/公式/圖片錯誤0，17個公式片段嚴格解析成功。隱藏視窗測試使用獨立設定與只改時間的副本，沒有取得實際播放器截圖；觀感、SVG縮放與PDF匯出待老師驗收。第1週連結已加，保留原lec01與全部第3章老師版本；本次先交本機試做，網站本機建置成功，講義/附圖/下載檔讀回一致，近似預覽換頁與備註展開通過，尚未同步雲端；老師驗收後才展開KP02–04。

- 2026-10-14 — 依老師要求改版網站的投影片下載頁:`scripts/build_docs.py` 的 `write_slides_index` 改為一週一個頁籤、一個頁籤一張表(教材、格式、下載),教材欄顯示對應講義的標題;`mkdocs.yml` 新增 `pymdownx.tabbed`(`alternate_style: true`);`slides/FORMATS.md` 補一句說明。idl-2026-fall、course-template、pr-2026-fall 三個倉庫使用相同設計。
- 2026-10-14 — backpropagation新版教材雲端同步完成：內容版本ab8c011，課程網站發佈工作38455448883成功。當時的線上講義已撤下，現行教材見[進度表第 3 週](schedule.md)。當時的線上講義、第3週進度及下載頁皆含50頁課堂版與360頁完整版連結；30張講義附圖已逐檔比對。兩份下載檔與已同步版本位元組完全一致，且與本機JSON解析內容相同（Windows換行經標準化）：課堂版SHA-256 79a9a61e0294c59c90052dd777b024a051e47d851c4c58d44f3cc2bfb05ac096；完整版SHA-256 45455b024c5b931437055769ce60710583a4247e8015977f71abb63ebf2fe09a。精準範圍同步70個教材/連結/紀錄檔，網站建置與結構檢查通過；49個既有草稿/人工修改檔雜湊未變，其他本機紀錄與導覽草稿保留未上傳。實際觀感、SVG縮放與PDF匯出仍待老師確認。

- 2026-10-14 — 老師授權「同步雲端」。本次同步backpropagation全章新版講義、50頁課堂版、360頁完整版、對應附圖/繪圖程式及第3週連結；保留其他本機草稿與人工編輯。結構檢查無FAIL、講義公式全對應、360頁近似預覽溢出0，播放器兩種尺寸裁切已修正並重檢。本次內容將由既有課程網站發佈流程更新，線上讀回與下载雜湊尚待確認。

- 2026-10-13 — 依老師指定「大學生、4小時」完成backpropagation第3章KP01–16重製：新增 lectures/lec03-backprop-optimization-v2.md、slides/lec03-backprop-optimization-v2.jbd.json（50主線＋310延伸＝360內容頁，16個Frame、376步）及課堂版 lec03-backprop-optimization-v2-core.jbd.json（50頁、66步）。規劃淨授課200分鐘、休息40分鐘，主線估178分鐘。30張不同講義附圖包含21張數值圖、3張依投影片原生節點/Connector生成的流程圖、6張來源原圖；所有簡報圖片已內嵌，講義圖全部本機可讀。完整保留來源範例、公式與練習選項/提示，明列來源更正及補充，不附練習答案。195個講義公式全對應，427個數學片段嚴格解析錯誤0，結構及內容稽核FAIL 0、360頁近似預覽最終溢出0。播放器1.0.1在1280×720與1920×1080各檢查360頁、392停點及16次返回；發現3頁4個小幅裁切後補高並重檢。測試使用獨立設定、縮短動畫及隱藏視窗定時回呼，實際觀感、SVG縮放與PDF匯出仍待老師確認。保留N3假設輸入0.0008及N6圖中數值/文獻識別碼的提醒並寫明理由；備註會隨下載公開。第3週加入新版講義及兩個簡報連結，網站本機建置成功。保留全部舊版、備份與人工修改，未修改共用腳本/技能/自動化；此階段交付本機預覽，尚未提交或同步到雲端。

- 2026-10-13 — 依老師要求啟動 backpropagation 全章講義與簡報重製。已讀更新後 `view-from-text` 與 `LEVELS.md`，讀取 CCC-LNS 第3章現行主文、16個 KP、教授祕笈、互動數值例與附圖，完成暫存盤點表。依新技能 §1 第10–12點，待老師確認知識單元表、教材程度與簡報時長後才開始批次製作；暫提研究生程度、6小時（淨300分鐘，每KP18.75分鐘，精簡主線），主線估74頁、延伸估200頁。擬新增整章 `lec03-backprop-optimization-v2` 講義及簡報，保留既有版本與人工修改。此階段尚未製作新講義或簡報，也未同步到雲端。

- 2026-10-13 — 依老師要求更新課程網站的 JianBauDau 播放器下載連結與顯示版本為 1.0.1，指向 `ndhuccc/IDL115` 的 `player-v1.0.1` 公開下載檔；同步投影片格式說明。本機網站建置成功，doctor 無 FAIL；透過既有課程網站發佈流程更新。

(最新的在最上面。格式:`YYYY-MM-DD — 決定或異動內容`)

- 2026-10-27 — 依老師要求,JianBauDau 播放器下載連結由 1.0.2 改為 1.0.3(新增填色透明度、漸層、陰影、多邊形與曲線、折線;進入 Frame 後頁面填滿整個畫面;連接線畫在物件上方且端點貼合形狀輪廓):`scripts/build_docs.py`、`slides/FORMATS.md`。Release `player-v1.0.3` 已發佈於 ndhuccc/IDL115。

- 2026-10-14 — 依老師指示刪除舊版 backpropagation v2 教材:`lectures/lec03-backprop-optimization-v2.md`、`slides/lec03-backprop-optimization-v2.jbd.json`、`slides/lec03-backprop-optimization-v2-core.jbd.json`,以及 `assets/figures/lec03-bp-v2-*` 與 `assets/figures/src/lec03-bp-v2-*`(Git 歷史仍保留)。`schedule.md` 第 3 週列改為連到 KP01–KP16 十六份講義與全章地圖加十六份簡報,`mkdocs.yml` 導覽由 `build_docs.py` 重新產生;捨棄先前未提交、連到已不存在檔案(lec03-kp01-optimization-introduction 等)的導覽草稿。`mkdocs build` 成功,第 3 章十六頁講義與簡報下載頁都產生,講義連結的圖片與簡報檔都存在。老師已在 JianBauDau 修改 KP01–KP16 的簡報並要求保留修改版:KP01–KP05 已提交;KP06–KP16 本機版本為老師修改版,KP06 的第一頁銜接條就地改為「KP01–KP05 都把梯度當成已知量」。雲端網站要重新發佈後才會移除 v2 頁面。
- 2026-10-14 — 批次 F 由主代理依序完成,第 3 章 16 個知識點全部以新版技能重做完畢:KP15 過參數化網路的收斂保證(4 頁)、KP16 全章總結(4 頁)與全章地圖頁(1 頁,獨立檔 `slides/lec03-kp00-chapter-map.jbd.json`,原生節點加連線,五個階段);講義 `lectures/lec03-kp15-overparameterized-convergence.md`、`lec03-kp16-chapter-synthesis.md`,圖程式 `assets/figures/src/lec03-kp15-figures.py`(3 張圖,含「n=3、p=10 的最小平方」「d=2、n=3 二次啟用網路寬度實驗」「p=50 兩筆樣本 δ 與步數」)與 `lec03-kp16-figures.py`(1 張圖,15/15/2000 筆的多項式訓練/驗證/測試誤差)。稽核:KP15、KP16 簡報 FAIL 0(WARN 為 T1 時間估計與 N6),講義 FAIL 0 WARN 0。整合:列出 16 份簡報的標題鏈與銜接條逐頁讀過,修正 KP06 第一頁(「KP01–KP05 都把梯度當成已知量」)與 KP10 第一頁(接 KP09 留下的「一個全域學習率顧得了所有維度嗎?」)的銜接條。來源更正重點:不把「所有局部極小等於全域極小」推廣到一般網路(只在定理條件下,且 k=1 時零損失不存在)、「O(log 1/ε)」稱線性收斂要說明是對精度的對數依賴、Proposition 5 的網路型態(KP15 說全連接 ReLU,KP16 說殘差)統一依 KP15、刪除「六階工具鏈」說法改用問題對工具表、§7.3 文獻條目未逐篇核對只當作來源列舉的方向。寬度實驗發現:k≥4 沒到零損失的 5 次是步長太大發散(改小步長全部到達),不是假局部極小。未處理:KP01–KP05 的本機簡報檔被編輯器重新匯出過(多出步驟與圖片 alt「image」),稽核會出現 FAIL,尚未決定保留或還原;v2 講義與簡報、`lec03-bp-v2-*` 圖待老師決定;`schedule.md` 與導覽未加入第 3 章各 KP;技能新功能尚未同步到 course-template 與 pr-2026-fall。
- 2026-10-14 — 批次 E 用 3 個子代理平行處理(KP12 平坦極小值與 SAM 動機、KP13 基本 SAM、KP14 高效與自適應 SAM,各 4 頁共 12 頁;大學生、4 小時):講義 `lectures/lec03-kp12-flat-minima-and-sam-motivation.md`、`lec03-kp13-vanilla-sam.md`、`lec03-kp14-efficient-and-adaptive-sam.md` 與同名簡報,圖程式 `assets/figures/src/lec03-kp12-figures.py`、`lec03-kp13-figures.py`、`lec03-kp14-figures.py`(8 張圖)。主代理重跑稽核:三份簡報 FAIL 0(WARN 為 T1 時間估計約 16 分、N6 講義數字未上簡報)、三份講義 FAIL 0 WARN 0;KP14 最後一頁補上「留給 KP15」並重排為 4 頁。例子設定:KP13 玩具碗 η=0.02、ρ=0.5、起點 (10,2),KP14 同碗同 ρ(60 步實驗 η=0.05)。來源更正重點:尖銳解損失上升為二次成長而非指數、Newton 法與大 batch 必陷尖銳改為有條件的經驗傾向、SAM 不保證平坦解(碗上 85 步後被 GD 超越)、忽略 dε*/dw 的誤差 0–11%、SWP 只有 ε 期望無偏而梯度不保證、ASAM 縮放條件僅在 γ=0 精確成立、刪除 SDS「省 50–70%」。未查證的引用(Keskar、Hoffer、Goyal、Dinh、ESAM、ASAM、SAM 的 ρ 搜尋範圍)標為 [補充]。
- 2026-10-14 — 批次 D 改用 3 個子代理平行處理(KP09 SGD 收斂 4 頁、KP10 AdaGrad 4 頁、KP11 RMSProp 與 Adam 5 頁;大學生、4 小時,共 13 頁):講義 `lectures/lec03-kp09-sgd-convergence.md`、`lec03-kp10-adagrad.md`、`lec03-kp11-rmsprop-and-adam.md` 與同名簡報,圖程式 `assets/figures/src/lec03-kp09-figures.py`、`lec03-kp10-figures.py`、`lec03-kp11-figures.py`(共 8 張圖)。新增簡報產生工具 `.agents/skills/view-from-text/tools/deckkit/`(kit、flow、fit、add_fig 與說明)。主代理重跑稽核:三份簡報 FAIL 0(WARN 為 T1 時間估計 16–18 分、N6 講義數字未上簡報,皆說明)、三份講義 FAIL 0 WARN 0,縮圖無溢出。來源更正重點:全梯度下降界用 ‖w0−w*‖²/(2ηt)(來源常數對 η 較小時不成立)、固定步長 SGD 殘差平台正比於 η(帶寬正比 √η)、1/√k 步長不滿足 Ση²<∞、刪除 AdaGrad「有效步長衰減到 10⁻⁷」說法、Adam 不做偏差修正時步長是被放大(第 1 步 3.16 倍)而非停擺、Adam 改稱「常用預設之一」。KP10 用 η=1、KP11 用 η=0.5(RMSProp 第一步會放大約 3.16 倍)。
- 2026-10-14 — 依新版技能依序完成批次 C(KP06 反向傳播 5 頁、KP07 SGD 4 頁、KP08 小批次與 epoch 4 頁;大學生、4 小時,共 13 頁):全新撰寫講義 `lectures/lec03-kp06-backpropagation.md`、`lec03-kp07-sgd.md`、`lec03-kp08-mini-batch-and-epoch.md`(各附練習、完整解題示範與來源更正)與同名簡報,圖程式 `assets/figures/src/lec03-kp0608-figures.py`(3 張圖)。稽核:三份簡報 `audit_deck.py --lecture --speaker-notes --level undergrad --narrative --minutes --source` FAIL 0;三份講義 `audit_lecture.py --source` FAIL 0、WARN 0。來源更正重點:反向傳播不是梯度下降(只算梯度)、SGD 雜訊幫助逃出鞍點等說法不採為結論、批次方差 σ²/b 僅對獨立抽樣成立(無放回要乘有限母體修正)、刪除「GPU 利用率低於 5%」與「全批次易收斂到尖銳極小值」的無依據說法。v2 講義與簡報待整章完成後再處理。

- 2026-10-14 — 依新版技能依序完成批次 B(KP03 停止準則、KP04 線搜索與最陡下降、KP05 動量;大學生、4 小時、各 4 頁共 12 頁):全新撰寫講義 `lectures/lec03-kp03-stopping-criteria.md`、`lec03-kp04-line-search.md`、`lec03-kp05-momentum.md`(各附練習與完整解題示範、來源更正)與同名簡報,圖程式 `assets/figures/src/lec03-kp0345-figures.py`(5 張圖)。稽核:三份簡報 `audit_deck.py --lecture --speaker-notes --level undergrad --narrative --minutes --source` FAIL 0;三份講義 `audit_lecture.py --source` FAIL 0、WARN 0。已刪除舊的 KP01 與 KP03 檔案(講義、簡報、圖、腳本)。來源更正重點:動量在二次函數上把穩定上限由 2/λmax 放寬為 2(1+α)/λmax(來源「動量不會讓不安全的學習率變安全」過於籠統)、線搜索回溯成功條件為 η ≤ 2(1−c)/L。

- 2026-10-14 — 依新版技能試做第 3 章 KP02(大學生、4 小時、經老師同意用 5 頁):全新撰寫講義 `lectures/lec03-kp02-gradient-descent-and-learning-rate.md`(含兩張圖、誤差倍率表、w² 例子、解題示範與來源更正)與 5 頁簡報 `slides/lec03-kp02-gradient-descent-and-learning-rate.jbd.json`,圖程式 `assets/figures/src/lec03-kp02-lr-figures.py`。稽核:`audit_deck.py --lecture --speaker-notes --level undergrad --narrative --minutes --source` FAIL 0;`audit_lecture.py --source` FAIL 0、WARN 0。已刪除舊的 KP02 檔案(另一個 session 的講義、簡報、備份與圖,以及 `-undergrad` 版)。

- 2026-10-14 — 依新版技能試做第 3 章 KP01(大學生、4 小時):老師確認盤點後,全新撰寫講義 `lectures/lec03-kp01-optimization-as-search.md`(含兩張圖、成本表、解題示範)與 4 頁簡報 `slides/lec03-kp01-optimization-as-search.jbd.json`(每頁有銜接條、講者備註),圖程式 `assets/figures/src/lec03-kp01-search-figures.py`。稽核:`audit_deck.py --lecture --speaker-notes --level undergrad --narrative --minutes 200 --kps 16 --source` FAIL 0;`audit_lecture.py --source` FAIL 0、WARN 0。取代舊的 `lec03-kp1-parameter-search.jbd.json`(已刪除)。尚未加入 `schedule.md`/導覽。

- 2026-10-14 — 老師要求把盤點報告的格式與批次處理寫進技能:新增 `.agents/skills/INVENTORY_FORMAT.md`(八部分固定格式:設定、章級知識地圖、備課筆記、頁序與銜接表、講義與檔案、批次建議與子代理、補充與取捨、請你確認或調整)。`view-from-text` 與 `textbook-lecture-notes` 動手前都要交此報告;整章不一次做完,第一批試做 1 個 KP,之後每批 3–4 個 KP,並必須先詢問老師是否使用多個子代理平行處理(未明說同意就依序)。尚未同步到 course-template 與 pr-2026-fall。

- 2026-10-14 — 老師決定:每個 KP 的簡報頁數不得超過 6 頁(含延伸頁與續頁),agent 必須深度消化來源、依學生程度與簡報時長建構章級與 KP 級知識地圖(老師確認)後,再全新撰寫講義與投影片。技能新增:`NARRATIVE.md` §0(知識地圖與全新撰寫);`LEVELS.md` §7.2–§7.3 改為「細度對應 3–6 頁、放不下的細節放講義」,延伸頁計入 6 頁上限並取消獨立成檔;`audit_deck.py` 新增 `--max-pages-per-kp`(U1,預設 6)與 `--source`(O2 原創性);`audit_lecture.py` 新增 `--source`(L10);`AUDIT_CHECKLIST.md` 新增 S10、S11。尚未同步到 course-template 與 pr-2026-fall。

- 2026-10-14 — 依老師審閱 backprop v2 講義與簡報的意見(頁與頁缺乏邏輯脈絡、延伸頁氾濫、空頁與填充頁、備註套話、Frame 標題被截斷、講義是投影片逐頁轉錄)強化技能:新增 `.agents/skills/NARRATIVE.md`(備課五步、單元敘事弧、銜接條、禁止做法);`view-from-text` 新增 §3E、盤點表的備課筆記與頁序銜接表、Frame 短標題、延伸頁上限與獨立成檔、練習頁規範、備註規範、交付時讀三遍與抽樣自讀;`audit_deck.py` 新增 S1–S4、V1、P2、T2、`--narrative`(R1、R3)、`--outline`;`AUDIT_CHECKLIST.md` 新增 R、S 節;`textbook-lecture-notes` 新增 §4.8 與 `scripts/audit_lecture.py`(L1–L9)。尚未同步到 course-template 與 pr-2026-fall。

- 2026-10-13 — 老師決定:`view-from-text` 加入「簡報時長」。盤點出 KP 數後依 `n × 25` 分鐘建議時長(≤6 個 KP 3 小時、7–9 個 4.5 小時、≥10 個 6 小時),由老師決定後算每 KP 預算並決定細度(完整、標準、精簡);主線放不下的內容做成「延伸:」頁,不刪。`LEVELS.md` 新增 §7;`audit_deck.py` 新增 `--minutes`、`--kps`;`AUDIT_CHECKLIST.md` 新增 T 節。尚未同步到 course-template 與 pr-2026-fall。

- 2026-10-13 — 依老師要求以大學生程度新增 KP02 投影片 `slides/lec03-kp02-gradient-descent-learning-rate-undergrad.jbd.json`(12 個單元、36 頁,中英對照、含講者備註;名詞定義、η=0.05 連續更新表、倍數表與 w² 第三步為補充並已標示)。`view-from-text` 新增規則:不分篇幅,產生簡報前都要先列知識單元表並等老師確認(SKILL §1 第 11 點、AUDIT K1)。與另一份同名主題的 `lec03-kp02-gradient-descent-learning-rate.jbd.json` 並存,檔名以 `-undergrad` 區分。

- 2026-10-13 — 老師決定:講義與投影片技能加入「教材程度」選項(一般大眾、高中生、大學生、研究生、專業人員;預設研究生)。新增共用程度表 `.agents/skills/LEVELS.md`;`textbook-lecture-notes` 與 `view-from-text` 開始前先問程度;`audit_deck.py` 新增 `--level`(檢查每頁公式區塊數與中文正文字數);`AUDIT_CHECKLIST.md` 新增 Q 節;`AGENTS.md` §5.1、§5.11 加提示。尚未同步到 course-template 與 pr-2026-fall。

- 2026-10-13 — KP02／KP03 本機交付驗證完成：主代理重跑內容與結構檢查均無 FAIL，15 張講義附圖全部對應；51 頁近似預覽文字溢出 0，全部 9 張總覽及最後修改的 2 頁完整預覽已人工檢視。保留 KP03 的單一 N3 提醒：原文 0.00001 是高原進展的例示降幅，頁面已標示，並非計算結果。結構檢查只提醒每頁備註會隨下載公開。網站本機建置成功，doctor 無 FAIL。既有 KP01 兩份簡報雜湊未變，未動技能、共用腳本或自動化；尚未提交或同步。

- 2026-10-13 — 依老師確認「好，新增這兩個版本」，由兩個子代理分別以專案 `view-from-text` 製作 KP02「梯度下降與學習率」與 KP03「收斂與停止準則」，主代理整合與人工稽核。新增 `slides/lec03-kp02-gradient-descent-learning-rate.jbd.json`（6 單元、27 內容頁、33 鏡頭）及 `slides/lec03-kp03-convergence-criteria.jbd.json`（4 單元、24 內容頁、28 鏡頭），各有同名講義、附圖與 `assets/figures/src/` 可重現程式。兩者為 16:9、中英對照、自主學習、每頁講者備註，原題全部選項與提示保留，不附選項答案。KP02 的 10 張附圖完整涵蓋原六面板與數值例；無生成資料的原圖保留原始內容，位圖裝入 SVG 容器並非向量重畫。KP03 的 5 張圖區分原 SVG 定性驗證曲線與原公式計算的數值軌跡。澄清原教材 Cauchy 年份、步長與收斂保證條件、一維極大值與鞍點的差別；依原程式核對 Run20：起點 0.02 已達停止條件而更新零次，起點 0.30 在第 11 次更新後停止。第 3 週講義及投影片連結已整合，導覽由既有工具產生。此階段交付本機草稿與近似預覽；講者備註會隨檔案下載，JianBauDau 實際播放、兩種視窗構圖與 PDF 匯出仍待老師確認，尚未提交或同步到雲端。

- 2026-10-13 — 依老師確認，使用專案 `view-from-text` 新增 KP01「最佳化就是參數搜尋」本機草稿：`slides/lec03-kp01-optimization-introduction.jbd.json` 與對應講義 `lectures/lec03-kp01-optimization-introduction.md`。共 3 個知識單元、15 個內容頁（原估 12 頁，4 道檢核題各自拆頁）、18 個鏡頭步驟，中英對照、每頁有講者備註；保留原有 11 頁 KP1 版本。新增 2 張定性曲線圖及可重現程式 `assets/figures/src/lec03-kp01-figures.py`；原教材的三步驟、方法分岔及全章地圖用可編輯節點重建。原文對所有二階方法與平坦度的概括敘述加上適用條件，未加入硬體時間估算。講義及投影片連結已加入第 3 週，網站導覽由既有建置工具產生。結構檢查無 FAIL，內容稽核 FAIL 0、WARN 0，預覽 15 頁、文字溢出 0，網站本機建置成功。預覽是近似渲染；尚待老師在 JianBauDau 確認實際播放、排版及 PDF 匯出。此階段交付本機預覽，尚未同步到雲端。

- 2026-10-13 — 新增 `diagram-design` 技能(`.agents/skills/diagram-design/`,樣式指南已客製為投影片深色色票)與第 3 週 KP1 投影片 `slides/lec03-kp1-parameter-search.jbd.json`(11 頁,中英對照、含講者備註;第 7–10 頁的玩具例子與成本表為補充,已標「[補充]」)。附兩張 diagram-design 圖 `assets/figures/idl-kp1-*`(程式在 `assets/figures/src/`)。老師試用後再決定是否同步到 course-template 與 pr-2026-fall。

- 2026-10-13 — `student-template/` 新增 `AGENTS.md`(給學生的 AI agent 作業助理規範,內容同 `assignments/ai-agent-prompt.md` 並改成 Repo 內使用的版本)、`CLAUDE.md`,README 加一行說明。已推送到 `ndhuccc/idl-2026-hw-template`。

- 2026-10-13 — 老師決定:(1) HW 01 暫時從網站導覽拿掉,等內容定了再放:`assignments/hw01/README.md` 改名為 `README.draft.md`,並在 `mkdocs.yml` 加 `exclude_docs`(還原:改回 `README.md` 並刪除 `exclude_docs` 兩行);(2) 新增給學生的 AI agent 提示詞 `assignments/ai-agent-prompt.md`(建 Repo、習作與 AI 使用紀錄、準備交付文件、繳交、LabTube、口試準備、期末專題),已加到作業說明頁連結與側邊導覽;`scripts/sync_nav.py` 在該檔存在時列入導覽。

- 2026-10-13 — 老師提供 LabTube 網址 http://134.208.2.44:5005;`assignments/README.md`(作業繳交說明頁)加入 LabTube 網址、學生手冊與 PDF 連結,並在繳交流程加上「到 LabTube 登記 Repo 與上傳執行結果」一步。

- 2026-10-13 — 新增 LabTube 學生手冊的課程網站版:`assignments/labtube-student-manual/`(`index.md`、27 張截圖、PDF),內文改成本課程設定(idl-2026-fall、`idl-2026-hw-<學號>`、`ndhuccc/idl-2026-hw-template`),作業說明與老師導覽已加連結。截圖是 pr-2026 示範課程的畫面(課程名稱、`pr-2026-hw-…` 名稱不同),手冊開頭已註明;如要換成 idl 版截圖,需用 LabTube 開發版建立 idl 示範課程重拍。

- 2026-10-13 — 依老師同意建立學生作業範本 Repo `ndhuccc/idl-2026-hw-template`(Public、Template repository,內容為 `student-template/` 目前版本,只含骨架與檢查工具,沒有解答與成績)。網址已寫入 `assignments/README.md`;尚待向學生公告。

- 2026-10-13 — 老師決定:課程簡稱 `idl-2026`(學生作業 Repo 為 `idl-2026-hw-<學號>`);上課地點工A337(每週四下午);助教顏榮興、李哲瑋;Office Hour 週一 10:00–11:00。已寫入 `semester.toml` 並套用,`assignments/README.md`、`hw01`、`SETUP.md`、`student-template/README.md` 的 `<課程簡稱>` 已替換。作業與專題確切截止日待定。

- 2026-10-13 — 老師決定:期末考 15%、期末專題 20%(教學計畫表合計 35%);已寫入 `syllabus.md` 並更新公式。老師要求拿掉先前加的「公開專題 Repo 不得含個資」一條。`scripts/sync_nav.py` 的小修同意同步至範本與 pr-2026-fall;HW 01 內容與日期待內容與日期決定後再做。

- 2026-10-13 — 老師決定並已寫入:(1) 評分照教學計畫表:平時(含出缺席與課堂參與)20%、期中 25%、期末考與期末專題 35%、作業 20%;(2) 刪除範例實驗 `labs/`(Lab 01–03 不計分),連同 `release_schedule.toml`、README、lec01、schedule 的相關連結;(3) 第 17 週(12/31)期末考,期末專題改為學生上傳影片(8–12 分鐘,YouTube 不公開,連結繳交 e 學苑)加 GitHub 報告,不做現場發表;(4) 作業 Repo 維持 Private,期末專題另開獨立 Repo,繳交時才設為 Public;(5) 生成式 AI 使用政策採用課程網頁規則(可用任何 AI 工具,commit 訊息須寫 AI-Tool、AI-Prompt、AI-Reason、Human-Judgment 四欄位,多次小量提交,教師可隨機請學生說明 commit)。來源:老師的課程網頁 <https://ndhuccc.github.io/CCC-LNS/IDL_115/Ch01-introduction-history/idl115-w1-dl-intro-history.html>。網頁的 HW1–3 只有週次時間窗(第 3→6、8→11、12→15 週),沒有確切日期,已照樣寫入課綱與進度表。另小修 `scripts/sync_nav.py`:沒有對應資料夾的固定導覽項(如已刪除的 labs/)不再列入,避免 mkdocs 警告;此修改尚未同步到範本與 pr-2026-fall。

- 2026-10-13 — 老師決定:上課為每週四;`schedule.md` 依教學計畫表改為 17 週(中英對照主題),第 9 週 11/05 期中考、第 17 週 12/31 期末考/專題發表;第 10 週 11/12 全校運動會停課,RNN(一)改為自主學習(做法 A)。範例實驗 Lab 01–03 保留,排在第 1、3、4 週。首頁與課綱加入教學計畫表的課程目標(中英對照),學習目標依週次主題改寫(老師同意)。

- 2026-10-13 — 依老師指示用最新的 `ndhuccc/course-template` 建立本學期 Repo `ndhuccc/idl-2026-fall`(Private)。原本 10/08 試用建立的同名 Repo 已改名為 `ndhuccc/idl-2026-fall-old` 保留(含範例值,未刪除)。訪談結果:課名「深度學習導論」、課號 CSIE3544AA、2026 秋季、國立東華大學資訊工程學系、江政欽 教授、開學週 2026-09-07;課號、學分、課程描述與教科書取自東華 115/1 教學計畫表(no=115104437)。已套用 `new_semester.py`。

- 2026-10-12 — 同步 `view-from-text` 技能:自讀完整性、計算完整性、符號定義、練習附提示、講義附圖(§4F)、講者備註(§4G)、英文完整句子;`tools/audit_deck.py` 新增 N3、P1、O1、N6 檢查(自 pr-2026-fall 同步通用改進)。

- 2026-10-12 — 新增 `assignments/labtube.md`(LabTube 老師導覽),並在 AGENTS.md、SETUP.md、assignments/README.md 加入指引(自 pr-2026-fall 同步)。

- 2026-10-12 — 同步 `view-from-text` 技能新規則與工具(中英對照、Frame 標準樣式、`tools/audit_deck.py`、`tools/preview_deck.py`),自 pr-2026-fall 同步通用改進。

- 2026-10-20:lec04 含漫畫簡報(中文 18 + 英文 18,約 72 MB)已放入 `slides/comics/`(不列在下載頁首層清單,但會隨網站發佈)。尚未在 JianBauDau 實際匯入驗證。

- 2026-10-30:lec04 KP01/02/04/06/08 部分頁面改為圖形為主並補原生連接線;泡泡與想法雲依文字放大。簡報連接線仍偏少(KP01–KP09、KP11 為 0 或剛補),待決定是否補;KP02/03/04 有少數空文字節點待確認。

- 2026-10-30:第6週 KP05 稀疏連接與權重共享已發佈(講義、四張圖、中英簡報各 13 頁)。第6週其餘:KP02 延後,KP06–KP10 與全章地圖尚未做。簡報沿用 lec04 的原生圖解做法,未用 view-from-text-v3。

- 2026-10-30:第6週 KP06 平移等變已發佈(講義、三張圖、中英簡報各 13 頁,簡報用預設的 page-to-teaching-diagram 做法)。第6週其餘:KP02 延後,KP07–KP10 與全章地圖尚未做。

- 2026-10-30:第6週 KP07 已發佈(講義、三張圖、中英簡報各 36 頁)。老師決定:簡報不設頁數上限,以「老師沒講解,學生自主閱讀也能學會」為目標,避免嚴重壓縮內容。KP05、KP06 簡報(各 13 頁)是在此決定之前製作,內容較精簡,可視需要擴充。第6週其餘:KP02 延後,KP08–KP10 與全章地圖尚未做。
- 2026-10-30 21:04 — 老師說「推送導學版」:第 6 週 KP05(34 頁)、KP06(33 頁)簡報改用 self-study-teaching-deck 導學版風格重做並取代 `slides/` 原 13 頁版(中英各一份,共 4 檔)。`check_coverage.py` 全覆蓋、`check_style.py --style guided` 通過、`check_slides.py` 無 FAIL(僅「講者備註公開」警告,老師尚未明確確認)、`mkdocs build` 無 ERROR/WARNING。未做:JianBauDau 編輯器逐頁人工確認;英文版標題長的幾頁有文字溢出警告;建頁腳本未存入 repo(依賴暫存模組)。KP07 簡報仍為舊版 36 頁,KP02、KP08–KP10 與全章地圖待補。
- 2026-10-30 — 老師要求用導學版重做其他未用新技能製作的 KP 簡報,選「第6週剩下 4 個 KP」、每個 KP 做完就推送:KP07 已完成(43 頁,中英各一份;`check_coverage` 全覆蓋、`check_style --style guided` 通過、`check_slides` 無 FAIL)。接著 KP01、KP03、KP04;之後第1–4週待老師決定。
- 2026-10-30 — 導學版重做(每個 KP 做完就推送):KP01 已完成(41 頁;`check_coverage` 26/26 錨點、`check_style --style guided` 通過、`check_slides` 無 FAIL)。接著 KP03、KP04;之後第1–4週待老師決定。
- 2026-10-30 — 導學版重做:KP03 已完成(43 頁;`check_coverage` 26/26、`check_style --style guided` 通過、`check_slides` 無 FAIL)。接著 KP04;之後第1–4週待老師決定。
- 2026-10-30 — 導學版重做:KP04 已完成(45 頁;`check_coverage` 27/27、`check_style --style guided` 通過、`check_slides` 無 FAIL)。第 6 週 KP01、03、04、05、06、07 簡報皆已是新技能製作;KP02(延後)、KP08–KP10 與全章地圖待補。第1–4週共約 48 個 KP 待老師決定是否同樣重做。
- 2026-10-30 22:00 — 老師說「把第6週的講義和簡報先完成」:KP08「偵測器與池化」講義(中英對照、大學部、兩張圖)與導學版簡報 46 頁(中英各一份)完成並推送;`audit_lecture.py` FAIL 0、`check_coverage` 26/26、`check_style --style guided` 通過、`check_slides` 無 FAIL。更正來源:右上塊中位數 5.5 應為 4.5。接著 KP09、KP10、KP02、全章地圖。
- 2026-10-30(時間為推算)— 第 6 週 KP09「池化的局部不變與下採樣」講義(中英對照、大學部、兩張圖)與導學版簡報 42 頁(中英各一份)完成並推送;`audit_lecture.py` FAIL 0、`check_coverage` 27/27、`check_style --style guided` 通過、`check_slides` 無 FAIL。同時修正 KP08 推送時 `schedule.md` 簡報欄的一處連結格式錯誤。接著 KP10、KP02、全章地圖。
- 2026-10-30(時間為推算)— 第 6 週 KP10「無限強先驗、動態池化與全域平均池化」講義(中英對照、大學部、兩張圖)與導學版簡報 45 頁(中英各一份)完成並推送;`audit_lecture.py` FAIL 0、`check_coverage` 27/27、`check_style --style guided` 通過。接著 KP02、全章地圖。
- 2026-10-30(時間為推算)— 第 6 週 KP02「LeNet 與典型 CNN 骨架」(自主學習)講義(中英對照、大學部、兩張圖)與導學版簡報 45 頁(中英各一份)完成並推送;`audit_lecture.py` FAIL 0、`check_coverage` 27/27、`check_style --style guided` 通過。更正來源:前四層約 3,000/全連接 57,000+ 改為逐層算出 2,616/59,134(95.8%)、池化參數 12/32 與平均池化矛盾。接著全章地圖 KP00。
- 2026-10-30(時間為推算)— 第 6 週全章地圖 KP00 導學版簡報 11 頁(中英各一份)完成並推送;`check_style --style guided` 通過、`check_slides` 無 FAIL。第 6 週 KP01–KP10 與全章地圖至此全部完成(中英文簡報皆為 self-study-teaching-deck 導學版)。
- 2026-11-04 17:28 — 第 7 週開始製作(老師 2026-11-04 決定):來源為 CCC-LNS IDL_115 第 4 章 KP11–KP16(第 6 週只用了 KP1–KP10),程度大學部、講義中英對照、簡報導學版中英各一份。預計 KP01 權重初始化、KP02 ImageNet 與 AlexNet、KP03 VGG、KP04 Inception、KP05 U-Net、KP06 ResNet、KP07 DenseNet 與後續及結論(KP06 拆成兩個),另做全章地圖 KP00;先試做 KP01、老師驗收後每批 3–4 個,依序處理,不派子代理。KP01 講義已完成(`audit_lecture.py` FAIL 0;`mkdocs build` 無 ERROR/WARNING;`sync_nav.py --strict` 通過),簡報待老師確認講義後再做。更正與補充:來源 AlexNet 損失式 (8) 疑為最小化 −P(標準為 −log P);AlexNet 輸入 224 與 11×11、stride 4 尺寸對不上(將於 KP02 處理)。
- 2026-11-04 18:16 — 第 7 週 KP01–KP07 講義全部完成(老師指示「先做完講義,再處理簡報」;依序處理,未派子代理寫作):KP01 權重初始化、KP02 ImageNet 與 AlexNet、KP03 VGG、KP04 Inception、KP05 U-Net、KP06 ResNet、KP07 DenseNet 與後續及本章回顧(來源 CCC-LNS IDL_115 第 4 章 KP11–KP16)。每份 `audit_lecture.py` FAIL 0,`sync_nav.py --strict` 通過,`mkdocs build` 無 ERROR/WARNING;每份附可重算的圖程式(`assets/figures/src/lec07-kpNN-figures.py`,數字都 assert)。對來源的更正:KP02 損失式 (8) 應為 −log P、AlexNet 輸入 224 與第一層尺寸對不上(227 才除得盡);KP05 來源「不補邊」與「輸出同尺寸」互相矛盾(572→388)。補充內容(公式推導、實驗、各模組通道數與 EfficientNet 常數)都標 `[補充]`。目前在分支 `claude/intelligent-noether-5nnngx`,尚未進 `main`,等老師驗收。簡報(導學版,中英各一份,含全章地圖 KP00)尚未做:第 6 週的建頁腳本沒進 repo,需依 `styles/guided.md` 與範例重寫一套。
- 2026-11-04 18:21 — 第 7 週 KP01–KP07 講義依獨立冷讀者檢查修正:KP01 習題 5 的梯度結論(輸入權重梯度此步仍相同,輸出權重梯度不同)、tanh 實驗輸入設定、JL 距離與距離平方、章節引用;KP02 圖說與 224×224、2010 與 2012 年份;KP04 早期模組敘述、倍數與百分比措辭、去掉來源圖號;KP05 動量(原論文 0.99,來源寫 0.9)與邊界權重圖、圖號;KP06 骨幹說法、瓶頸塊、式號;KP07 密集塊內不含池化、符號說明、U-Net 設定註記。所有數字經重算無誤。
- 2026-11-05 — 第 7 週 KP01–KP04 簡報完成(導學版,中英文各一份,放在 `slides/lec07-kp0N-*.jbd.json` 與 `-en.jbd.json`;由老師指示以新版 reasoning-led-teaching-deck 製作,建置程式在 jbd-maker 的 `outputs/idl-2026-fall/week07-v02～v05/`)。`check_slides.py` 無 FAIL;`schedule.md` 第 7 週列與四份講義已加簡報連結。英文版為 AI 翻譯、尚未經母語審閱;原生播放器逐頁播放尚未實測。KP05–KP07 簡報待做。
- 2026-11-05 — 第 7 週 KP05–KP07 簡報完成(導學版,中英文各一份;建置程式在 jbd-maker 的 `outputs/idl-2026-fall/week07-v06～v08/`)。第 7 週 KP01–KP07 簡報全部完成;KP00 全章地圖簡報尚未做。`check_slides.py` 無 FAIL。英文版為 AI 翻譯、尚未經母語審閱;原生播放器逐頁播放尚未實測。
- 2026-11-06 — 老師指示發布 KP06 新版:以 reasoning-led-teaching-deck 2.2.0 重做的 KP06 簡報（中英各一份）取代 `slides/lec07-kp06-resnet-residual-learning.jbd.json` 與 `-en`。建置程式與契約在 jbd-maker 的 `outputs/idl-2026-fall/week07-v09/lec07-kp06-guided/`。`check_slides.py` OK、預覽溢出 0、契約稽核 `--require-v2` 0 錯 0 警告。未完成:原生播放器逐頁播放未實測、英文版未經母語審閱;KP01–KP05、KP07 仍是舊版。
