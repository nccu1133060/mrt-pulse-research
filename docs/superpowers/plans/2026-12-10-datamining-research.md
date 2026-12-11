# 實作計畫：資料採掘研究（M0–M6、論文式報告）

> 規格：`docs/superpowers/specs/2026-12-10-datamining-research-design.md`（已核可）
> **執行方式**：Claude（Opus 5.5，medium）自行實作；每個 Task 完成後由 Codex 審查程式碼（`codex exec review`，唯讀）。
> 審查結果寫進 `HANDOFF.md`，由 Claude 修正並重測。
> 分支：`review/typhoon-nested-loto`（已有巢狀留一颱風的第一版，提交 e2aa242）
> **TDD**：每個行為一個測試，先看到紅燈再寫實作。新程式碼的測試放在 `tests/research/`；局部循環只跑當前測試檔，Task 收尾跑全套。

## 目標

用 CRISP-DM 流程與嚴謹的時序驗證，回答原始提案的 RQ1–RQ3（不另加研究問題），並做補充分析 A（特殊日誤差拆解）與 B（空間滯後），產出論文式報告 `docs/research/paper.md`。報告裡的每個數字都能用附錄指令重現。

## 架構

```
src/research/            新研究程式（v2 程式只做最小改動）
  folds.py               F0–F3、MAIN 的切分與防洩漏檢查
  models.py              M0–M5 的訓練與預測（共用 v2 特徵與 xgb_l1w 設定）
  features.py            改善特徵的計算（基準雨量、近期趨勢、去年同節日比例）
  network.py             全網每日總量模型與由上而下調和（M5）、神諭總量拆解（補充分析 A）
  spatial.py             空間權重矩陣、模型分數與天氣的空間滯後（補充分析 B）
  stacking.py            NNLS 堆疊（M6）
  stats.py               DM 檢定（Newey–West）、週區塊 bootstrap、MASE
  run_walkforward.py     執行全部模型 × 全部期間 → results/research/
  analyze.py             依日子類型、車站群、消融、SHAP、敏感度 → results/research/*.json
  build_report.py        從結果 JSON 產生論文表格與圖（docs/research/fig/）
tests/research/          對應測試（合成資料）
results/research/        指標 JSON（提交）；逐列預測 *.pkl（不提交）
docs/research/paper.md   論文本文
```

資料流：`model_table_allwx.pkl`（含 2023）→ `run_walkforward.py`（每期每模型的預測）→ `stacking.py` → `analyze.py` → `build_report.py` → `paper.md`

## Task 0：環境與資料（負責：Claude）

檔案範圍：`src/v2/download_months.py`、`src/v2/train_tabular.py`（catboost 改成延遲匯入）、`requirements.txt`、`HANDOFF.md`

1. 下載腳本讀清單改用 `requests`（Python 3.14 的 urllib 不接受 data.taipei 憑證）→ 用真實下載驗證。
2. 下載 2023 年 12 個月 → `data/processed/monthly_hist/`。
3. `train_tabular.py`：catboost 改成在 `name == "cat"` 時才匯入。
   - 先寫測試：沒裝 catboost 時，`import train_tabular` 不會失敗。
4. 重建 `model_table_allwx.pkl`（含 2023）。
   - 驗收：日期 2023-01-01 到 2026-10-31，有卡努的列，沒有「no 2023 data」警告。
5. `requirements.txt` 固定實際版本（REVIEW 第四優先）。

## Task 0b：預測時點改為前一晚 22:00（沿用期中提案；負責：Claude）

前提：Task 2 的 M4 已在 20:00 重現 v2 數字（差距 ≤ 0.05 個百分點）。
檔案範圍：`src/v2/dataset.py`、`tests/research/test_cutoff.py`

各個行為依序做紅→綠：
1. `dataset.py` 的預測時點改成參數 `CUTOFF_HOUR`（預設 22）。由它推出兩件事：
   - 颱風警報的截止時間：D-1 22:00。
   - 預測當下還沒觀測到的小時：D-1 的 22、23 時與 D 的 0、1 時。
   - 測試：CUTOFF_HOUR=20 時與現行常數完全相同（`LATE_HOURS = {20..23, 0, 1}`、截止 D-1 20:00）。
   - 測試：CUTOFF_HOUR=22 時，21:00 發布的警報算已知，23:00 發布的不算。
2. 重建 `model_table_allwx.pkl`（22:00），之後所有模型與颱風模組都用這份資料表。
3. 公告時間查核併入 Task 5 第 8 步：確認每個颱風停班日都在 22:00 前公告。

## Task 1：巢狀留一颱風（含卡努）＋經驗貝氏車站係數（負責：Claude）

檔案範圍：`src/v2/typhoon_nested.py`、`src/v2/typhoon_v2.py`、`tests/test_typhoon_nested.py`

1. 用含 2023 的資料表重跑 `typhoon_nested.py`，得到正式數字，並與不含 2023 的結果對照。
2. 新增候選做法「全天雨量＋時段形狀＋**依車站群收縮**的車站係數」，讓巢狀內層一起挑選。
   - 測試（紅→綠）：某群只有一站時，該站係數收縮到群平均；樣本多時接近自己的值。
3. 結果寫入 `results/v2/typhoon_nested_loto.json`，勾選 REVIEW_NOTES 的對應待辦。

## Task 2：期間切分與 M0–M4（負責：Claude）

檔案範圍：`src/research/folds.py`、`models.py`、`run_walkforward.py`、`tests/research/test_folds.py`、`test_models.py`

各個行為依序做紅→綠：
1. `folds.py`：F0（訓練 ≤2023-12-31，測試 2024-01..06）、F1–F3、MAIN。
   - 測試：每期訓練最後一天 < 測試第一天；`has_hist` 篩選只套用在訓練集。
2. M2 Ridge：特徵為 log 基準、日曆、雨量、車站類別 × 日子類型的交互項（稀疏 one-hot）。
   - 目標是 log(實際 / 基準)。
   - 測試：合成資料上能學回已知的比例；預測不為負。
3. M3 LightGBM：L1 目標＋相同的規模權重。
   - 調參預算與 XGBoost 相同（5 組設定，只在 F2 開發期挑）。
   - 測試：合成資料上權重確實影響結果（加權後大站的誤差變小）。
4. M0、M1、M4：沿用 v2 的 `base_pred` 與 `fit_predict("xgb_l1w")`。
   - 冷啟動規則與 v2 相同。
5. 颱風停班列：所有模型都改用颱風模組（只用切點以前的颱風訓練），公平比較。
6. 執行全部 5 期 × M0–M4（背景，約 2–3 小時）→ `results/research/pred_{fold}.pkl`、`metrics_{fold}.json`。
   - 驗收：M4 在 F1–MAIN 的數字與 `walkforward_final.json` 相差 0.05 個百分點以內（重現性檢查）。

## Task 2b：最佳模型的改善特徵（負責：Claude）

檔案範圍：`src/v2/dataset.py`（只新增欄位與計算函式，不改既有欄位）、`src/v2/common.py`（新增特徵群組 `improve`）、`src/research/features.py`、`tests/research/test_features.py`

前提：Task 2 完成，M4 重現通過，才有比較基準。各個行為依序做紅→綠：
1. **基準雨量修正**：`base_rain_mean`、`rain_vs_base`。
   - 測試：合成資料中，基準挑到的 4 天與 `med4` 用的日子完全相同；只用今天以前的觀測雨量；特殊日被跳過時雨量也跟著跳過。
2. **近期趨勢** `trend2`。
   - 測試：人數不變的序列 → 1；穩定上升的序列 → 大於 1；只用今天以前的乾淨日。
3. **去年同節日比例** `hol_prev_ratio`。
   - 測試：只用切點以前的年份；沒有歷史時為空值；樣本少的站往全網比例收縮。
4. **消融實驗**：M4 ＋各單項，以及三項全加，在 F1–F3 上跑。
   - 依規格 4.2b 的採用條件決定是否採用。採用的特徵併入 M2–M6 的最終版。
   - 結果寫入 `results/research/ablation_improve.json`。
5. 重建資料表（含新欄位），確認既有欄位與重建前完全相同（逐欄比對）。

> 場館活動不擴充、不另做研究（使用者指示：偏離主題）；只沿用 v2 既有的場館特徵。

## Task 3：M5 分層分解與補充分析 A（負責：Claude）

檔案範圍：`src/research/network.py`、`tests/research/test_network.py`

1. 由上而下調和：給定站×時預測與全網總量，按比例縮放。
   - 測試：縮放後每天的總和等於目標總量；各站比例不變。
2. 全網每日模型：每天一筆，目標是 log(全網實際 / 全網基準)，特徵為日子類型、連假、雨量、颱風。
   - 模型用 Ridge 與小型 GBM，在期內挑。
   - 測試：合成資料學回已知比例；只用切點前的日子訓練。
3. 神諭總量拆解：把預測縮放到實際總量後重算誤差。
   - 測試：神諭縮放後，全網每日誤差為 0。
4. 執行 M5 與補充分析 A 的表 → `results/research/analysis_a.json`。

## Task 3b：空間滯後（老師建議的地緣做法，補充分析 B；負責：Claude）

檔案範圍：`src/research/spatial.py`、`src/v2/dataset.py`（只新增天氣的空間滯後欄位）、`tests/research/test_spatial.py`

各個行為依序做紅→綠：
1. 空間權重矩陣 W：從 `data/geo/` 讀座標與路線順序，wᵢⱼ = e^(−dᵢⱼ/λ)，對角線為 0，每列加總為 1。
   - 測試：越近權重越大；沒有鄰居的站整列為 0。
   - 測試：轉乘站在不同路線的名稱（例如 BL板橋、Y板橋）對到同一站。
2. 模型分數的空間滯後（照老師的描述）：
   - 分數ᵢ = log(M4 預測ᵢ ÷ 基準ᵢ)
   - 分數ᵢ' = 分數ᵢ + ρ × Σⱼ wᵢⱼ × 分數ⱼ
   - 預測 = 基準ᵢ × e^(分數ᵢ')
   - 同一天、同一小時內計算。
   - 測試：ρ=0 時預測不變；所有站分數相同時，更新幅度與 ρ 成正比；只有一站分數不為 0 時，近的鄰站變動大、遠站接近 0。
   - 測試：輸入只有當天的模型預測與基準，不讀任何實際人數或誤差。
   - 誤差相關分三組比較：相鄰站、同類型但不相鄰、隨機兩站（拆開地緣和同類）。
     - 測試：合成資料中，只有「同類」效果時，相鄰站和同類不相鄰站的相關相同。
3. 天氣的空間滯後特徵：逐站預報雨量、陣風乘上 W。
   - 測試：W 為單位矩陣時等於原值；只用前一晚的預報。
4. 參數挑選：ρ ∈ {0, 0.1, 0.25, 0.5}，λ ∈ {1, 2 站或 0.8, 1.5 km}，距離分直線與沿線兩種，只在 F1–F3 挑。
5. 對照實驗：M4 有空間項 vs 沒有空間項，跑 F1–MAIN。
   - 依日子類型（RQ2，特別是颱風停班、颱風隔天）與車站類型（RQ3）拆開 WAPE，並報告相鄰站誤差相關是否下降。
   - 颱風日的參數改用巢狀留一颱風挑選。
   - 結果寫入 `results/research/analysis_b.json`。
6. 採用條件：F1–F3 整體改善，且沒有任何日子類型變差超過 0.05 個百分點。符合條件才把空間項併入 M4–M6 的最終版。

## Task 4：M6 NNLS 堆疊（負責：Claude）

檔案範圍：`src/research/stacking.py`、`tests/research/test_stacking.py`

1. NNLS 權重（基模型 M2–M5；若 Task 3b 採用空間項，M4 改用有空間項的版本）：非負、總和為 1。
   - 測試：已知最佳組合的合成資料能學回權重；權重不會出現負數。
2. 時序堆疊：第 k 期的權重只用第 k 期以前各期的樣本外預測。
   - 測試：用來學權重的日期全部早於該期測試的第一天。
3. 執行 → 各期權重與 M6 指標。

## Task 5：評估、檢定、解釋（負責：Claude）

檔案範圍：`src/research/stats.py`、`analyze.py`、`tests/research/test_stats.py`

1. DM 檢定（Newey–West，延遲 7 天）。
   - 測試：同一序列 d=0 時 t≈0；已知平移時檢定顯著。
   - 若有 statsmodels，比對它的 HAC 結果。
2. 週區塊 bootstrap（固定種子）。
   - 測試：同種子結果相同；區塊不會切開同一週。
3. 車站類型（RQ3，沿用原始提案三類）：
   - 轉乘站 = 經過 2 條以上路線（由 `data/geo/` 計算）。
   - 其餘站依「週末 ÷ 平日」比例分成通勤站與觀光站，分界只用 F1 訓練期的資料決定。
   - 測試：板橋、台北車站等已知轉乘站被判為轉乘站；分界不使用 F1 測試期以後的資料。
   - K-means 5 群放附表；原始三類只決定報告分組，模型內部（颱風車站係數收縮）用 K-means。
4. MASE、全網每日 MAPE（對照原始提案的初步數字）、依日子類型與車站類型拆開的 WAPE、敏感度表（拿掉場館站、拿掉最大 1% 與 5% 的站日）。
5. 消融實驗跨 F1–MAIN（歷史 → +節日 → +天氣 → +既有場館特徵）。
6. SHAP（XGBoost `pred_contribs`，每期抽樣 20 萬列）跨四期。
7. 特徵取得時間審查表（文件，不寫程式）。
8. **停班停課公告時間查核**（原始題目的核心假設，審查筆記 5.3 節）。
   - 從 `data/external/calendar/raw/` 與 `typhoon_history/raw/dgpa_nds` 整理 2023–2026 每個颱風停班日的公告時間。
   - 逐一確認都在 22:00 前公告；若有例外，在報告中標註該日。

## Task 6：相關研究（負責：Claude；使用者授權用瀏覽器裡的 Gemini 深度研究）

檔案範圍：`docs/research/related_work.md`

1. 用 Gemini 深度研究整理六個主題：
   - 軌道運輸需求預測
   - 颱風與極端天氣對運量的衝擊
   - 空間相依（空間滯後、空間計量、圖模型）
   - 階層式預測與調和
   - 時序交叉驗證與 DM 檢定
   - 小樣本事件建模
2. 每篇引用都要逐一核對出處（DOI 或出版頁），沒核對到的不放。
   - 查詢只寫公開主題，不放專案內部數據或個人資料。

## Task 7：論文與交件（負責：Claude）

檔案範圍：`src/research/build_report.py`、`docs/research/`、`README.md`（只加一行連結）、`HANDOFF.md`

1. `build_report.py` 從結果 JSON 產生表格（Markdown）與圖（PNG）。
   - 測試：表格裡的數字與 JSON 相同。
2. 撰寫 `paper.md`（規格第 6 節的架構）。
   - 附錄：重現指令、套件版本、種子、資料檢查碼、訓練時間。
3. 凍結設定：記錄設定雜湊值與 2026/11 的重跑指令。
4. 全套測試、Codex 審查、更新 `HANDOFF.md`。
5. 依 `finishing-a-development-branch` 列出三個收尾選項，等使用者選。

## 風險與停損

- 單一期間訓練超過 60 分鐘，或記憶體不足：減少 XGBoost 回合數並記錄。不靜默改設定。
- M4 重現差距超過 0.05 個百分點：先查原因，用 `systematic-debugging` 的原則找出差異來源，再繼續。
- 2026 已被看過多次：所有「採用或不採用」的決定只看 F1–F3。
