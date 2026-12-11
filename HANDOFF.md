# HANDOFF

## 預設實作方式（2026-12-10 使用者選定）

- Claude（Opus 5.5，medium）自行實作。
- Codex 審查程式碼（`codex exec review`，唯讀），審查結果寫在本檔，由 Claude 修正並重測。
- 規劃階段用 high，規劃完成後切 medium（使用者指示）。

## 目前工作

- 分支：`review/typhoon-nested-loto`（從 `review/tnzan-notes` 開出）
- 規格：`docs/superpowers/specs/2026-12-10-datamining-research-design.md`（已核可）
- 計畫：`docs/superpowers/plans/2026-12-10-datamining-research.md`

| Task | 內容 | 負責人 | 檔案範圍 | 狀態 |
|---|---|---|---|---|
| 0 | 環境與資料（含 2023） | Claude | `src/v2/download_months.py`、`src/v2/train_tabular.py`、`requirements.txt` | 進行中 |
| 0b | 預測時點改為前一晚 22:00（期中提案） | Claude | `src/v2/dataset.py`、`tests/research/test_cutoff.py` | 未開始（等 Task 2 重現通過） |
| 1 | 巢狀留一颱風（含卡努）＋群收縮 | Claude | `src/v2/typhoon_nested.py`、`src/v2/typhoon_v2.py`、`tests/test_typhoon_nested.py` | 第一版完成（不含 2023） |
| 2 | 期間切分與 M0–M4 | Claude | `src/research/{folds,models,run_walkforward}.py`、`tests/research/` | 未開始 |
| 2b | 最佳模型改善特徵（基準雨量、近期趨勢、去年同節日） | Claude | `src/v2/dataset.py`（只新增欄位）、`src/v2/common.py`、`src/research/features.py`、`tests/research/test_features.py` | 未開始 |
| 3 | M5 分層分解與補充分析 A | Claude | `src/research/network.py`、`tests/research/test_network.py` | 未開始 |
| 3b | 空間滯後（老師建議的地緣做法，補充分析 B） | Claude | `src/research/spatial.py`、`src/v2/dataset.py`（只新增天氣空間滯後欄位）、`tests/research/test_spatial.py` | 未開始 |
| 4 | M6 NNLS 堆疊 | Claude | `src/research/stacking.py`、`tests/research/test_stacking.py` | 未開始 |
| 5 | 評估、檢定、解釋 | Claude | `src/research/{stats,analyze}.py`、`tests/research/test_stats.py` | 未開始 |
| 6 | 相關研究（Gemini 深度研究） | Claude | `docs/research/related_work.md` | 未開始 |
| 7 | 論文與交件 | Claude | `src/research/build_report.py`、`docs/research/`、`README.md`（一行） | 未開始 |

所有 Task 的審查方都是 Codex。

## 環境

- Python 3.14.4。安裝套件用 `python -m pip`（`pip.exe` 被擋）。
- 必要套件：pandas、numpy、xgboost、lightgbm、scikit-learn、scipy、matplotlib；statsmodels 可選。
  - catboost 不是必要套件。
- Python 3.13 以上的 urllib 不接受 data.taipei 的憑證（格式檢查較嚴），所以下載清單改用 `requests`。
- 大型中間檔不在 repo 裡：`data/processed/*.pkl`、`monthly_hist/`、`results/**/*.pkl`。重建方式見 README。

## 驗證證據

- 2026-12-10，`python -m pytest tests -q` → 5 passed（提交 e2aa242）。
- 回歸檢查：用 `typhoon_v2.py` 重構前的程式在同一份資料（不含 2023）上跑，8 種做法的數字和重構後完全一致。
  - 這個比對方法已確認抓得到差異：和含卡努的舊結果比，出現 8 個不一致。

## 使用者規則（本專案）

- 研究問題維持原始提案的 RQ1–RQ3，不自行新增。需要額外分析時寫成「補充分析」，並註明支援哪個 RQ。
- 研究聚焦颱風、特殊日與地緣（空間相依）。場館活動偏離主題，不擴充、不另做研究，只沿用 v2 既有特徵。
- RQ3 的車站類別沿用原始提案的三類（通勤、轉乘、觀光），用客觀規則定義；模型內部用 K-means 5 群。
- 預測時點沿用期中提案：前一晚 22:00。

## 已知限制

- 2026 年 11 月的 OD 資料在 2026-12-10 尚未公布，乾淨測試要等公布後再跑。
- 巢狀留一颱風的第一版（不含 2023）：2024–26 誤差 64.4%，原本的做法是 39.0%。正式數字要等含卡努的版本。

## Codex 審查紀錄

### 第 1 輪（2026-12-10，`git diff review/tnzan-notes...HEAD -- src tests`，唯讀）

| # | 發現 | 分類 | 處理 |
|---|---|---|---|
| 1 | 巢狀留一會用「較晚」的颱風訓練 | 設計如此（留一驗證把颱風當獨立事件，衡量的是做法的挑選） | 不改程式；在 `typhoon_nested.py` 說明。照時間順序的版本是 `typhoon_fold.py` |
| 2 | 颱風跨切點時，切點後那天會參與訓練 | 已證實缺陷 | 已修：改成依資料列的日期篩選。新增測試 `test_rows_after_the_cut_never_train_even_within_one_typhoon` |
| 3 | 切點前沒有颱風時輸出 NaN，會覆蓋原本有效的預測 | 已證實缺陷 | 已修：回傳空結果，保留原預測。新增測試 `test_no_past_typhoon_returns_nothing_instead_of_nan` |
| 4 | 續跑只看檔案存不存在，設定不同也會被跳過 | 已證實缺陷 | 已修：核對模型與資料表，而且指標也要已寫入。新增 `test_runner.py` |
| 5 | F0 的天氣是否混入觀測值 | 待驗證風險 | 2023 年（訓練用）本來就以觀測值代替預報（v2 已記錄的限制）；評分期 2024 年以後使用真正的預報。重建資料表後查核 |
| 6 | 沒有 2023 的資料表，車站統計特徵會偷看未來 | 待驗證風險→已防護 | 執行器拒絕不含 2023 的資料表（`check_table`） |
| 7 | 預報 `previous_day1` 的實際發布時間是否早於切點 | 待驗證風險 | 併入 Task 0b（22:00）與 Task 5 的「特徵取得時間審查表」追查 |


### 第 2 輪（2026-12-11，`git diff 7bf7de1..9a3ff24 -- src tests`，唯讀）

| # | 發現 | 分類 | 處理 |
|---|---|---|---|
| 1 | 空間滯後的參數用 F1–F3 全部的實際值挑，又套回這幾期 | 已證實缺陷 | 已修：`spatial_time_ordered` 讓第 k 期只用更早的期間挑參數，F0 不加空間項。測試：改動未來期間的實際值，前面期間的參數與預測不變 |
| 2 | 每期先挑最好的模型再檢定，p 值偏樂觀 | 已證實缺陷 | 已修：只檢定事先指定的 M4 對 M1（規格的主要假設） |
| 3 | NNLS 用懲罰列近似「權重總和為 1」，不是精確解 | 已證實缺陷 | 已修：枚舉所有非零權重組合，用拉格朗日法求精確解。測試：100 萬列、目標無法被完美擬合時，與封閉解一致 |
| 4 | 神諭縮放的差額不能當「總量誤差占比」 | 已證實缺陷 | 已修：改名為「神諭縮放後誤差變化%」，論文照此解讀 |
| 5 | 日表快取不會跟著來源更新 | 已證實缺陷 | 已修：比較檔案修改時間 |
| 6 | 只存指標的執行，可能讓分析讀到舊的預測檔 | 已證實缺陷 | 已修：`check_run` 拒絕只存指標的執行，以及比指標新的預測檔 |
| 7 | `analyze.py` 無法從根目錄直接執行 | 已證實缺陷 | 已修：補上路徑設定，並加命令列測試 |
| 8 | 22:00 的切點不保證天氣預報當時已發布（`previous_day1` = 有效時間前 24 小時） | 待驗證風險，部分成立 | 中午前無法重抓預報；寫進論文的效度威脅。D 日 22、23 時的預報可能在 D-1 22:00 之後才發布（21 個營運小時中的 2 個） |
| 9 | 固定一週區塊可能低估跨週相關 | 待驗證風險 | 加做兩週區塊的敏感度分析 |

## 2026-12-11 初版狀態（11:15）

- **已完成並提交**：
  - 22:00 資料表；五期 M0–M4（`results/research/metrics_main22.json`）
  - 巢狀留一颱風，含卡努（`results/v2/typhoon_nested_loto.json`）
  - 三組改善特徵的消融實驗，全部不採用
  - 相關研究、論文初版（`docs/research/paper.md`、`tables_core.md`）
- **重現檢查**：M0、M1 與 v2 完全相同；M4 與 v2 相差 0.01–0.04 個百分點（容許 0.05）。原本計畫的 20:00 單獨重現改由這組對照取代，因為 C 槽空間不足，沒有保留 20:00 資料表。
- **未完成**：
  - 完整分析（M5、M6、空間滯後、DM 檢定、RQ3 車站類型）：佇列在 05:12 因系統資源不足（fork 失敗）中斷，沒有開始。11:11 起改用縮小的空間參數組合重跑（距離 2 種 × ρ 2 種），結果寫入 `results/research/analysis_main22.json`。
  - 「三項全加」的消融只跑完 F1。
- **環境**：
  - C 槽可用空間約 2 GB，大型中間檔要隨時清理。
  - 記憶體 7.6 GB，訓練時要關掉其他 App。
- **後續**：
  - 補完分析並更新論文第 7.1、7.2、7.3、7.4 節
  - 天氣預報改用 `previous_day2`
  - 2026/11 乾淨測試

## 2026-12-11 分析完成（縮小版空間參數）

- `results/research/analysis_main22.json`（11:26）：M5、M6、DM 檢定、RQ3、補充分析 A 與 B，已寫進論文第 7、9 節。
- 空間滯後只用縮小版參數組合（4 種）。完整 16 種在 11:27 開始補跑，結果存 `analysis_main22_grid16.json`；跑完後在論文 7.4 節比較兩版（使用者要求）。
- **提交作者**：這台電腦的 git email 是學校信箱，GitHub 會擋推送。本工作階段的提交一律用 `-c user.email=183062837+nccu1133060@users.noreply.github.com`，沒有改 git 設定。

## 2026-12-11 完整版空間參數（16 種）補跑完成（12:02）

- `results/research/analysis_main22_grid16.json`：各期都選到 ρ = 0，所有指標與縮小版完全相同。論文 7.4 節已加上兩版比較。
- 剩下的後續工作：天氣預報改用 `previous_day2`、2026/11 乾淨測試、「三項全加」消融補跑 F2–F3。

## 2026-12-11 使用者決定：開新的獨立 repo（12:58）

- 名稱：`nccu1133060/mrt-pulse-research`，**公開**，不使用 fork。
- 內容：完整歷史，加上三個分支：`main`、`review/tnzan-notes`、`review/typhoon-nested-loto`。原本的 fork `nccu1133060/mrt-pulse` 保留不動。
- 時機：這一輪剩下的項目全部跑完後再開，一次推送最終版。

## 2026-12-11 新 repo 已建立（13:20）

- https://github.com/nccu1133060/mrt-pulse-research：公開，不是 fork，git remote 名稱是 `research`。
- 推送了 `main`、`review/tnzan-notes`、`review/typhoon-nested-loto`。
- 預設分支設成 `review/typhoon-nested-loto`，讓首頁顯示論文格式的 README。舊 fork 的 `main` 沒有動。
- 之後的更新推送到 `research`。舊 fork（`origin`）停在 `e731cf5` 之後的版本。
- 颱風補充結果：
  - 90% 預測區間在站×時的涵蓋率是 88.4%，接近 90%。全網×日只涵蓋 5/9 天，區間偏窄。
  - 「群收縮車站係數」候選做法的巢狀誤差是 63.7%（原本 63.4%），不採用。

### Codex 審查第 3 輪（2026-12-11，`git diff 8f61427..2cc46a3 -- src tests`，唯讀）

| # | 發現 | 分類 | 處理 |
|---|---|---|---|
| 1 | 群收縮用的分群看過 2024–25 的颱風 | 已證實（洩漏） | 寫進論文：結果偏樂觀，但仍不採用，結論不變 |
| 2 | 颱風日空間的巢狀挑選，間接受到被留出颱風的影響（透過其他場的 M4） | 已證實 | 寫進論文：只當探索性結果 |
| 3 | `--update` 沒有核對資料列 | 已證實 | 已修：列數或鍵值不符時拒絕更新；測試 `test_merge_update_refuses_a_different_row_set` |
| 4 | 更新 M4 時 `m4_raw` 沒跟著更新 | 已證實 | 已修：`update_columns`；測試 |
| 5 | `--update --shap` 會丟掉 SHAP 結果 | 已證實 | 已修 |
| 6 | `--groups` 在精簡表上可能缺欄位 | 已證實 | 已修：只允許預設特徵組的子集（跨四期消融已砍掉） |
| 7 | 空間滯後特徵把鄰站缺值當成 0 | 已證實 | 已修：依有值的鄰站重新正規化，沒有鄰站時用本站的值；測試。天氣空間滯後消融在修正後才執行 |
| 8 | 凍結設定漏了部分檔案；LightGBM 參數讀錯地方 | 已證實 | 已修 |
| 9 | 乾淨測試的步驟會改到 `folds.py`；`--check` 不符時沒有回傳失敗 | 已證實 | 已修：`folds.CLEAN` 先定義好；不符時回傳 1 |
| 10 | 敏感度表遇到同分誤差時，沒有真的移除標示的比例 | 已證實 | 已修：照排名剛好移除指定比例；測試 |
| 11 | 90% 區間沒有正式的涵蓋保證 | 待驗證 | 論文改稱「探索性的經驗區間」 |
| 12 | `--groups` 消融的解讀範圍 | 待驗證 | 跨四期消融已砍掉，沒有使用 |
| 13 | 其他 tag 的 MASE 尺度 | 待驗證 | main22 使用同一份資料表，是正確的；其他 tag 沒有計算 MASE |

- 為了 20:00 交結論而砍掉的項目：跨四期特徵組消融、跨四期 SHAP（只做 MAIN）、20:00 單獨重現檢查。
- M3 改用調參後的設定（葉數 255），用 `--update` 重跑五期。

## 2026-12-11 20:20 合併前狀態

- 使用者決定提早合併：SHAP（MAIN，20 萬列）在 18:40–20:18 還沒算完，已停止。沒有結果，列為後續工作（建議改成 2 萬列）。
- PR：https://github.com/nccu1133060/mrt-pulse-research/pull/1（研究分支 → main，可以快轉）。
- 後續工作：SHAP、跨四期特徵組消融、`previous_day2` 天氣、2026/11 乾淨測試（設定已凍結，雜湊 `4bcb52ce…`）。
