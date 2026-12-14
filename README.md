# Multi-Modal Freight Risk, Lead-Time & Anomaly Engine

### Applied Machine Learning, Econometric Validation, Multi-Signal Escalation & Automated Decision Intelligence

**Prepared & Engineered by:** Guma Adolf — Founder & Lead Data Architect, **NG Advisory Co.** (UAE)  
**Email:** guma.adolf.da@gmail.com | **Phone:** +971 56 123 3978  
**LinkedIn:** https://www.linkedin.com/in/gumadolf | **GitHub:** https://github.com/gumaadolfda-blip  
**Portfolio & Live Apps:** https://ng-advisory-co.streamlit.app  

---

## Executive Summary & Project Objectives

Global freight networks operate across sea, air, rail, and road under shifting weather regimes, fuel price volatility, port/corridor pressures, and geopolitical risk. Relying on a single average forecast often hides high-risk shipments or anomalous transit behavior until delays cascade.

This project documents the **end-to-end engineering, experimentation, debugging, and iteration** behind **NG Advisory Co.’s Multi-Modal Freight Risk, Lead-Time & Anomaly Engine** built on `global_supply_chain_risk_2026.csv` (**5,000** shipment records, **14** raw columns, spanning **2024-01-01 to 2025-12-31**, with **0** missing values and **0** exact duplicate rows):

1. **Leakage-Safe Data Audit & Feature Engineering:** Inspect schema, data types, domain sanity bounds, class balance, and skewness while engineering **22** pre-transit features and strictly excluding `Lead_Time_Days` from disruption classification inputs.
2. **Track 1 — Transit Duration Forecasting (Regression):** Predict `Lead_Time_Days` across linear/regularized baselines (`OLS`, `Ridge`) and regularized `RandomForestRegressor` variants (`MAE`, `RMSE`, `RMSE_Gap`, `R²`).
3. **Track 2 — Disruption Detection (Classification):** Predict `Disruption_Occurred` (`61.26%` positive rate overall) using pre-transit signals, auditing drivers and probability thresholds (`0.35`, `0.40`, `0.50`, `0.60`) across `ROC-AUC`, `Precision`, `Recall`, and `F1`.
4. **Track 3 — Structural & Anomaly Detection (Unsupervised):** Fit `IsolationForest` (`contamination = 0.08`, **400** anomalies flagged) to compute normalized `anomaly_score` (`0.0–1.0`), compare anomaly vs. normal feature profiles, and combine three risk signals into `High-Risk Escalation`, `Watchlist`, and `Normal` tiers.
5. **Automated AI Triage, Artifact Export & Econometric / Out-of-Time Validation:** Generate per-shipment triage playbooks and an executive briefing memo (`freight_risk_engine/artifacts/`), run non-parametric tests and `statsmodels` `Logit` / `OLS` (HC3 robust SEs) econometric checks, and validate a tuned `XGBClassifier` on a strict chronological `80/20` holdout (`2025-08-12` to `2025-12-31`).

---

## Dataset & Key Exploratory Findings

* **Records & Schema:** **5,000** rows × **14** columns (`Shipment_ID`, `Date`, `Origin_Port`, `Destination_Port`, `Transport_Mode`, `Product_Category`, `Distance_km`, `Weight_MT`, `Fuel_Price_Index`, `Geopolitical_Risk_Score`, `Weather_Condition`, `Carrier_Reliability_Score`, `Lead_Time_Days`, `Disruption_Occurred`). All **5,000** `Shipment_ID`s are unique and all dates parse cleanly from `2024-01-01` to `2025-12-31`.
* **Target Distributions:**
  * `Disruption_Occurred`: **3,063** (`61.26%`) disrupted vs. **1,937** (`38.74%`) non-disrupted.
  * `Lead_Time_Days`: Mean **19.36** days, SD **31.41** days, median **8.25** days (IQR **2.11–21.21**), 90th percentile **51.53** days, 95th **80.81** days, 99th **169.86** days, max **236.39** days (**skewness = 3.349**).
* **Transport Mode & Weather Patterns:**
  * `Sea` has the longest transit times (**39.803** mean / **21.790** median / **112.180** p90 days), followed by `Rail` (**19.954** mean) and `Road` (**16.452** mean), while `Air` is fastest (**1.644** mean / **0.930** median).
  * Disruption rates are even across transport modes (**0.610–0.617**) but vary sharply by weather: `Hurricane` = **1.000** (`990/990`), `Storm` = **0.795**, `Fog` = **0.481**, `Rain` = **0.420**, and `Clear` = **0.370**.

---

## Modeling, Econometric & Validation Results

### Track 1: `Lead_Time_Days` Regression & Regularization Refinement

* **Full-Rank Linear Baseline (`14` numeric predictors, matrix rank `15 / 15`):** Both `OLS` and `Ridge (alpha=1.0)` achieved `Train_MAE = 15.6421 / 15.6418`, `Test_MAE = 15.1019 / 15.1014`, `Train_RMSE = 25.5411`, `Test_RMSE = 24.9265 / 24.9262`, `Train_R² = 0.3357`, and `Test_R² = 0.3798`.
* **`RandomForestRegressor` Variants (`111` encoded features, `4,000` train / `1,000` test):**

| Variant | Train MAE | Test MAE | Train RMSE | Test RMSE | RMSE Gap | Train R² | Test R² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `RF Baseline (unconstrained)` | 0.3954 | 1.1584 | 0.7510 | 2.1694 | 1.4184 | 0.9994 | 0.9953 |
| `RF Leaf=3` | 0.5467 | 1.1604 | 1.0619 | 2.1701 | 1.1082 | 0.9989 | 0.9953 |
| `RF Leaf=5` | 0.7518 | 1.2325 | 1.4876 | 2.3313 | 0.8437 | 0.9977 | 0.9946 |
| `RF Depth=18, Leaf=3` | 0.5467 | 1.1600 | 1.0623 | 2.1696 | 1.1073 | 0.9989 | 0.9953 |

`RF Depth=18, Leaf=3` trims the train-vs.-test RMSE gap by ~`0.31` days vs. the unconstrained baseline while keeping `Test_MAE = 1.1600` and `Test_R² = 0.9953`.

### Track 2: `Disruption_Occurred` Classification & Threshold Audit

* **Pipeline Benchmark (`0.50` cutoff):** `LogisticRegression` led on `Test_ROC_AUC` (**0.8291**) and `Test_Precision` (**0.8731**) with `Test_Recall = 0.6623` and `Test_F1 = 0.7532`; `GradientBoostingClassifier` led on `Test_Recall` (**0.7765**) and `Test_F1` (**0.7784**) with `Test_ROC_AUC = 0.8243` and `Test_Precision = 0.7803`; `RandomForestClassifier` recorded `Test_ROC_AUC = 0.8121`, `Test_Precision = 0.8159`, `Test_Recall = 0.7015`, and `Test_F1 = 0.7544`.
* **Threshold Audit (`111` features, test positive rate `0.613`):** Lowering the threshold from `0.50` to `0.40` increases recall and F1 (`LogisticRegression`: `Recall = 0.8613`, `F1 = 0.7916`, `Precision = 0.7323`, `FN = 85`; `GradientBoostingClassifier`: `Recall = 0.8809`, `F1 = 0.7953`, `Precision = 0.7248`, `FN = 73`), whereas raising to `0.60` increases precision (`0.8592` and `0.8595`) while reducing recall (`0.6770` and `0.6688`).

### Track 3: Anomaly Detection & Multi-Signal Escalation (`5,000` Shipments)

Using `IsolationForest` (`contamination = 0.08`, flagging **400 / 5,000** shipments), predicted lead time (`>= p75 = 21.07` days), and predicted disruption probability (`>= 0.50`):

* **High-Risk Escalation (`P1`):** **1,776** shipments (`35.52%`) — mean actual lead time **40.2049**d (`pred = 40.1066`d), mean predicted disruption prob **0.8991**, mean `anomaly_score = 0.4072`, actual disruption rate **0.9285**.
* **Watchlist (`P2`):** **949** shipments (`18.98%`) — mean actual lead time **11.1697**d (`pred = 11.1708`d), mean predicted disruption prob **0.4865**, mean `anomaly_score = 0.3973`, actual disruption rate **0.5901**.
* **Normal (`P3`):** **2,275** shipments (`45.50%`) — mean actual lead time **6.4936**d (`pred = 6.5295`d), mean predicted disruption prob **0.2837**, mean `anomaly_score = 0.3600`, actual disruption rate **0.3754**.
* **Anomaly Drivers & Synthetic Artifacts:** Flagged anomalies (`is_anomaly == 1`) have shorter mean distance (**5,334.04 km** vs. **7,910.15 km**), higher mean `weather_severity` (**1.7000** vs. **1.3711**), higher `Geopolitical_Risk_Score` (**5.5040** vs. **5.0398**), and higher `compound_external_risk` (**16.7533** vs. **14.3161**). Top anomaly records—such as `SC-13945` (`Road` on `Los Angeles -> Busan`, `Storm`, `anomaly_score = 1.0000`) and `SC-10208` / `SC-14742` / `SC-13760` / `SC-12224` (`Hurricane` paired with `Air`/`Rail` or `0.50`-day lead times)—highlight isolated feature combinations and synthetic dataset mismatches.

### Step 7 & Step 8: Automated Triage, Artifacts & Econometric / Out-of-Time `XGBClassifier`

* **Exported Artifacts (`freight_risk_engine/artifacts/`):** Generates `scored_shipments.csv`, `high_risk_triage_queue.csv`, `executive_briefing.md`, and `model_benchmarks.json` using a deterministic executive generator (offline/no-key safe) with an optional `OPENAI_API_KEY` synthesis path when configured.
* **Econometrics (`scipy` & `statsmodels`):**
  * Mann-Whitney U tests confirm significant shifts between disrupted and normal shipments in `Lead_Time_Days` (median **10.69** vs. **6.24**, $p = 2.08 \times 10^{-62}$), `Geopolitical_Risk_Score` (**5.80** vs. **4.00**, $p = 9.22 \times 10^{-57}$), and `Carrier_Reliability_Score` (**0.74** vs. **0.78**, $p = 2.03 \times 10^{-8}$).
  * Because `Hurricane` has a **1.0000** (`990 / 990`) disruption rate (causing quasi-complete separation in unpenalized MLE), fitting `Logit` on non-hurricane shipments (`n = 4,010`) converges cleanly (`McFadden Pseudo R² = 0.1550`, `LLR p = 1.5620e-177`), showing significant odds ratios for `Storm` (`8.0268`, $p < 0.0001$), `Fog` (`1.6088`, $p < 0.0001$), `Geopolitical_Risk_Score` (`1.2634`, $p < 0.0001$), and `Carrier_Reliability_Score` (`0.2267`, $p < 0.0001$).
  * HC3-robust `OLS` on `Lead_Time_Days` (`R² = 0.6235`, `Adj R² = 0.6225`) shows `Sea` (**+38.4906**d), `Rail` (**+18.0392**d), `Road` (**+15.2916**d) vs. `Air`, and `Hurricane` (**+47.5383**d), `Storm` (**+14.0233**d), `Fog` (**+3.9007**d), `Rain` (**+1.8611**d) vs. `Clear`, alongside `Distance_km` (**+0.0025**/km) and `Geopolitical_Risk_Score` (**+0.8894**). Including `Disruption_Occurred` alongside weather and geopolitical risk flips its conditional coefficient to **-0.9240** days ($p = 0.0209$) due to post-shock conditioning on mediators (vs. **+17.0914** days unconditionally, `Adj R² = 0.0701`).
* **Out-of-Time `XGBClassifier` (`80%` Train `2024-01-01` to `2025-08-12`, `n = 4,000` | `20%` Future Test `2025-08-12` to `2025-12-31`, `n = 1,000`):** Reached `best_iteration = 136`, **Out-of-Time ROC-AUC = `0.8041`**, **PR-AUC = `0.8840`**, **Accuracy = `71.10%`**, **F1 = `0.7664`** (`Precision = 0.7560`, `Recall = 0.7770`), led by `Weather_Condition` (`0.4267` gain), `Risk_Vulnerability_Ratio` (`0.1129`), `Geopolitical_Risk_Score` (`0.0759`), and `Route_Lane` (`0.0732`), with calibrated future risk tiers (`Low Risk`: **246** shipments, **29.67%** disruption rate, **6.90**d avg lead time; `Medium Risk`: **384** shipments, **54.17%** disruption rate, **9.16**d avg lead time; `High Risk`: **370** shipments, **88.92%** disruption rate, **38.23**d avg lead time).

---

## Repository Structure

```text
multi-modal-freight-risk-engine/
├── README.md
├── global_supply_chain_risk_2026.csv
├── freight_risk_engine_notebook.ipynb
└── freight_risk_engine/
    └── artifacts/
        ├── scored_shipments.csv
        ├── high_risk_triage_queue.csv
        ├── executive_briefing.md
        └── model_benchmarks.json
```
````[cite: 44]

---

### One Quick Check Before We Build the App
Notice in **Step 5** of the notebook that `preprocessor` is referenced inside `Pipeline([("prep", preprocessor), ("model", estimator)])` even though the `ColumnTransformer` definition cell isn't shown in the saved JSON snippet. When we build the Streamlit app next, should we load the pre-scored `freight_risk_engine/artifacts/scored_shipments.csv` and `model_benchmarks.json` directly for instant rendering plus allow interactive what-if scenario scoring?
