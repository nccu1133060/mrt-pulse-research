# 相關研究（2026-12-10 整理）

> 方法：用網頁搜尋逐篇查詢，**每一篇都對到出版頁、DOI 或索引頁**後才收錄（核對來源列在最後一欄）。
> 原本計畫用瀏覽器裡的 Gemini 深度研究；當晚模型訓練占滿記憶體，改用不佔本機記憶體的網頁搜尋。
> 查詢只用公開的研究主題，沒有放入專案資料。

## 1. 颱風與極端天氣對軌道運量的衝擊

- **Zhou 等（2021）**，*Analyzing spatio-temporal impacts of extreme rainfall events on metro ridership characteristics*，Physica A 577, 126053。
  - 用深圳地鐵 2017–2018 年 5–9 月的刷卡資料，分析強降雨與颱風對運量的時空影響與韌性：颱風越強，運量韌性越差；持續降雨會拉長恢復時間。
  - 與本研究的關係：本研究 EDA 發現臺北颱風停班後隔天就回到基準附近，和「持續降雨才拖長恢復」的說法一致。
  - 核對：[RePEc/IDEAS](https://ideas.repec.org/a/eee/phsmap/v577y2021ics0378437121003265.html)
- **Jiang & Lin（2022）**，*Ridership and Human Mobility of Metro System under the Typhoon Weather Event: A Case Study in Fuzhou, China*，Urban Rail Transit 8(1): 32–44，doi:10.1007/s40864-022-00164-z。
  - 福州地鐵颱風前後比較：系統、車站、起訖對三個層級受影響的程度不同。
  - 與本研究的關係：支持「同時看全網總量與各站分配」的分層設計（M5、補充分析 A）。
  - 核對：[Springer](https://link.springer.com/article/10.1007/s40864-022-00164-z)
- **臺北的既有證據**：一篇以 SARS 期間臺北捷運運量為主題的預印本（arXiv:0811.2464）順帶提到，颱風停班停課會讓日運量減少 50–80%。
  - 我們沒有找到專門預測臺北颱風日各站運量的研究，這是本研究可以補上的空白。
  - 核對：[arXiv](https://arxiv.org/pdf/0811.2464)
- **一般天氣與大眾運輸**：多數研究發現雨天會減少運量，但效果因運具、季節與城市而不同。
  - 例如 Stover & McCormack 研究 Pierce County 的公車：雨天在各季都使運量下降。
  - 與本研究的關係：本研究 EDA 發現雨天平日只少約 2%、週末少約 10%，與「休閒旅次對天氣較敏感」的文獻一致。
  - 核對：[Journal of Public Transportation 15(1)](https://digitalcommons.usf.edu/jpt/vol15/iss1/6)

## 2. 車站層級運量預測與空間相依

- **梯度提升樹用於地鐵短期預測**：北京三站的 GBDT 短期運量預測（Sustainability 8(11): 1100, 2016），結論是能處理非線性與共線性。
  - 核對：[MDPI](https://www.mdpi.com/2071-1050/8/11/1100)
- **空間異質性**：以空間加權的 XGBoost 集成預測車站日運量（平日、週末、假日分開）。
  - 核對：[TRID](https://trid.trb.org/View/2744883)
- **時空深度學習**：DST-TransitNet 指出許多傳統模型忽略相鄰站之間的相關性。
  - 核對：[arXiv:2410.15013](https://arxiv.org/html/2410.15013v1)
- **空間計量的空間滯後模型**：Anselin（1988），*Spatial Econometrics: Methods and Models*，Kluwer（Studies in Operational Regional Science 4）。
  - 區分「空間滯後」與「空間誤差」兩類模型。本研究的補充分析 B（老師建議的做法：每站先有分數，再加上依距離衰減的鄰站分數）屬於空間滯後的形式。
  - 核對：[Springer](https://link.springer.com/978-90-247-3735-2)
- **研究空白**：我們沒有找到同時結合「車站層級、颱風與特殊日、梯度提升、空間相依」的研究。

## 3. 階層式預測與調和

- **Hyndman, Ahmed, Athanasopoulos & Shang（2011）**，*Optimal combination forecasts for hierarchical time series*，Computational Statistics & Data Analysis 55(9): 2579–2589，doi:10.1016/j.csda.2011.03.006。
  - 階層式時間序列（例如全網 → 各站）的預測要能加總一致；常見的做法是由下而上與由上而下。
  - 本研究的 M5 採用由上而下：先預測全網總量，再用 M4 的比例分配到各站。
  - 核對：[作者頁](https://robjhyndman.com/publications/hierarchical/)

## 4. 模型與堆疊

- **XGBoost**：Chen & Guestrin（2016），KDD '16，doi:10.1145/2939672.2939785。核對：[arXiv:1603.02754](https://arxiv.org/abs/1603.02754)
- **LightGBM**：Ke 等（2017），NIPS 2017，pp. 3146–3154。核對：[NeurIPS](https://neurips.cc/virtual/2017/poster/9099)
- **堆疊**：
  - Wolpert（1992），*Stacked Generalization*，Neural Networks 5: 241–259。
  - Breiman（1996），*Stacked Regressions*，Machine Learning 24: 49–64。Breiman 主張權重限制為非負，這正是 M6 的 NNLS 堆疊。
  - 核對：[Breiman 技術報告](https://stat.berkeley.edu/sites/default/files/tech-reports/367.pdf)、[Springer](https://link.springer.com/doi/10.1007/BF00117832)

## 5. 評估方法

- **CRISP-DM**：Wirth & Hipp（2000），*CRISP-DM: Towards a standard process model for data mining*，Proc. 4th Int. Conf. on the Practical Applications of Knowledge Discovery and Data Mining, pp. 29–39。本研究的流程與論文架構依此安排。
  - 核對：[BibBase](https://bibbase.org/network/publication/wirth-hipp-crispdmtowardsastandardprocessmodelfordatamining-2000)
- **時間序列的交叉驗證**：Bergmeir & Benítez（2012），*On the use of cross-validation for time series predictor evaluation*，Information Sciences 191: 192–213，doi:10.1016/j.ins.2011.12.028。
  - 建議用分塊的方式評估時間序列。本研究的四期滾動回測就是依時間分塊。
  - 核對：[Monash](https://research.monash.edu/en/publications/on-the-use-of-cross-validation-for-time-series-predictor-evaluati/)
- **巢狀交叉驗證**：Varma & Simon（2006），*Bias in error estimation when using cross-validation for model selection*，BMC Bioinformatics 7: 91。
  - 在同一份交叉驗證裡挑模型又報告誤差，成績會偏樂觀；建議使用巢狀交叉驗證。這是本研究「巢狀留一颱風」的依據。
  - 核對：[PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC1397873/)
- **Diebold–Mariano 檢定**：Diebold & Mariano（1995），*Comparing Predictive Accuracy*，Journal of Business & Economic Statistics 13(3): 253–263。
  - 允許預測誤差有序列相關。Diebold（2012，NBER w18391）提醒小樣本可能失真，所以本研究同時報告區塊 bootstrap。
  - 核對：[EconPapers](https://econpapers.repec.org/RePEc:bes:jnlbes:v:13:y:1995:i:3:p:253-63)、[NBER](https://www.nber.org/papers/w18391)
- **Newey–West 變異數**：Newey & West（1987），Econometrica 55(3): 703–708。
  - 核對：[IDEAS](https://ideas.repec.org/a/ecm/emetrp/v55y1987i3p703-08.html)
- **區塊 bootstrap**：Künsch（1989），*The Jackknife and the Bootstrap for General Stationary Observations*，Annals of Statistics 17(3): 1217–1241，doi:10.1214/aos/1176347265。
  - 核對：[Project Euclid](https://projecteuclid.org/euclid.aos/1176347265)
