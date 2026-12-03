# Technical Explanation: 10-Year Gold Database, Analysis & Forecasting Model

This document explains every design decision in this project—from how the 10-year Indian gold database was constructed, to what the 10-year data analysis reveals, to how the internal-only machine learning model predicts the next trading day's price.

---

## 1. Data Sourcing & Database Design (`build_gold_database.py`)

### Why `goldpulseindia.in` Was Not Used
The initial endpoint (`https://www.goldpulseindia.in/api/history?location=hyderabad&days=3000`) failed for two reasons:
1. It enforces a hard limit of `days` between `1` and `365`.
2. Inspection of its 365-day output showed repeating arithmetic increments (for example, identical `11390, 12434, 9325` sequences in Dec 2025 and Nov 2026), making it unsuitable as an authentic historical dataset.

### Why World Gold Council MCX India Was Selected
We queried the World Gold Council chart endpoint (`https://fsapi.gold.org/api/goldprice/v13/chart/main`) in **1-year chunks** from `2016` through `2026`. Querying 10 years in one request downsamples the series, whereas 1-year windows return **every single MCX India trading day** (`mcx_am_inr` and `mcx_pm_inr`, quoted in INR per 10g of 24K 999 gold).

- Because MCX trades in India in INR, these quotes already embed historical Indian import-duty changes (such as the July 2024 duty reduction) and USD/INR exchange-rate shifts.
- They represent bullion benchmark rates (excluding 3% retail GST and local jeweller premiums).

### Continuous Daily Calendar vs. Trading Days
To satisfy a daily-frequency database across 10 full years (`2016-12-02` to `2026-12-02`, `3,653` rows):
- On each of the **`2,551` MCX trading days**, `gold_24k_inr_per_10g` uses the PM settlement (`mcx_pm_inr`), falling back to `mcx_am_inr` if PM is absent.
- On weekends, market holidays, and `2026-12-02` (not yet published in WGC's feed at build time), the price is forward-filled from the last settled trading day and explicitly flagged with `is_trading_day = 0` and `source = 'forward_fill'`.
- `22K` and `18K` per-gram prices are computed using standard Indian hallmark purity ratios: `24k * (22 / 24)` and `24k * (18 / 24)`.

---

## 2. Exploratory Data Analysis (`eda_gold.py`)

### Why Analysis Filters to `is_trading_day == 1`
Roughly 30% of calendar days (`1,102 / 3,653`) are forward-filled market-closed days with `0%` return. Running return, volatility, or forecast accuracy calculations on forward-filled days would artificially deflate volatility and make a naive persistence forecast look artificially accurate. All statistical and ML work therefore operates on the **`2,551` actual trading days**.

### Key Statistical Findings (2016-12-02 to 2026-12-01)
- **Long-Term Appreciation**: 24K gold rose from **₹2,840.10/g** (`2016-12-02`) to **₹12,455.00/g** (`2026-12-01`)—a **+338.54% cumulative gain** (**15.93% CAGR**).
- **10-Year Extremes**: Minimum **₹2,720.80/g** (`2016-12-22`), maximum **₹17,523.10/g** (`2026-01-29`).
- **2025–2026 Regime Shift**:
  - From 2017–2024, annualized volatility stayed mostly between `8.4%` and `12.6%` (except 2020's pandemic spike to `19.23%`).
  - In **2025**, gold surged **+73.82%** (`₹7,630.80/g` → `₹13,264.00/g`) with `16.38%` volatility.
  - In **2026** (through `2026-12-01`), annualized volatility jumped to **28.55%**, including the worst single-day drop of **-10.58%** on `2026-02-02` shortly after the `₹17,523.10/g` peak.
- **Return Properties**:
  - Daily trading log-returns have mean `+0.0580%`, standard deviation `0.9286%`, and **excess kurtosis `27.474`** (extreme fat tails).
  - **Linear autocorrelation** across lags `1..10` is weak (`+0.0475`, `-0.0583`, ..., `+0.0765` at lag 9), confirming that daily direction is noisy.
  - **Squared-return autocorrelation** is strong at lags `1–2` (`0.1625`, `0.1622`), confirming volatility clustering (large moves tend to follow large moves).
  - **Monthly seasonality**: Over the 10-year sample, January (`+4.99%` avg), April (`+2.79%` avg, `90%` positive months), August (`+2.49%`), October (`+2.34%`, `80%` positive months), and December (`+1.90%`) showed the strongest historical averages, while March (`-0.22%`) and November (`-1.29%`) lagged.

The four charts generated in `plots/` (`eda_1_price_trend.png`, `eda_2_return_distribution.png`, `eda_3_rolling_volatility.png`, `eda_4_monthly_seasonality.png`) visualize these four dimensions individually.

---

## 3. Machine Learning Formulation (`train_gold_models.py`)

### Core Constraint: Zero External Factors
Every feature is computed strictly from the historical gold series itself (`gold_24k_inr_per_g`, `mcx_am_inr_per_10g`, `mcx_pm_inr_per_10g`) and each row's calendar timestamp. No USD/INR, COMEX, interest rate, inflation, or macro indicators are used.

### Why Predict Log-Returns Instead of Raw Prices
Gold expanded **6.4×** from its 2016 low (`₹2,720.80/g`) to its 2026 peak (`₹17,523.10/g`).
- Tree-based models (`RandomForest`, `XGBoost`, `LightGBM`) **cannot extrapolate** beyond the maximum target value seen in training. A tree trained on `2017–2024` (prices `< ₹7,940/g`) predicting raw INR prices would cap every prediction in `2025–2026` near `₹7,940/g` and fail completely.
- Predicting the **next-day log-return** $r_{t+1} = \ln(P_{t+1} / P_t)$ and reconstructing $\hat{P}_{t+1} = P_t \cdot \exp(\hat{r}_{t+1})$ makes both the target and all ratio-based features **scale-invariant** across every price regime.

### Engineered Internal Features (`33` features)
All features at day $t$ are strictly causal (computed using only data up to day $t$):
1. **Short-term & multi-horizon returns**: `log_ret_1` and lags `2..10`, plus cumulative log-returns over `5d`, `10d`, `21d`, and `63d`.
2. **Trend & mean-reversion ratios**: `price / SMA(w) - 1` for `w` in `{5, 10, 21, 63, 200}`, relative MACD `(EMA12 / EMA26) - 1`, `RSI(14) / 100`, 20-day Bollinger z-score, and relative distance from 20-day high/low and 252-day high.
3. **Realized volatility**: Rolling standard deviation of daily log-returns over `5d`, `21d`, `63d`, plus short-to-medium volatility ratio `vol_5d / vol_21d`.
4. **Internal MCX intraday structure**: Intraday return `ln(PM_t / AM_t)` (`am_pm_ret`), its lag `am_pm_ret_lag1`, overnight gap `ln(AM_t / PM_{t-1})`, and `has_am_quote` indicator (handling the `119` trading days where AM was absent by setting `AM = PM`).
5. **Calendar & trading-gap encoding**: `days_since_prev` (capturing 2–5 day weekend/holiday gaps) and cyclical `sin`/`cos` encodings for day-of-week and month.

After the 252-trading-day feature warm-up window, `2,266` usable samples remain (`2017-12-05` to `2026-11-30`, each paired with its known next trading day through `2026-12-01`).

---

## 4. Validation Strategy & Model Comparison

### Strictly Chronological Splits (Zero Look-Ahead Bias)
- **Train (`70%`, `1,586` days)**: `2017-12-05` to `2024-04-12`
- **Validation (`15%`, `340` days)**: `2024-04-15` to `2025-08-01` (used for model selection & PyTorch early stopping)
- **Holdout Test (`15%`, `340` days)**: `2025-08-04` to `2026-11-30` (completely unseen regime including the 2026 volatility surge)
- **Walk-Forward Test**: Retraining every `21` trading days (~1 month) on an expanding window across the entire test period.

### Why `Ridge (L2)` Won Out-of-Sample
On the **Holdout Test** set (`2025-08-04` to `2026-11-30`):
- **`Ridge (L2)`** achieved the lowest RMSE (**`236.837 INR/g`** vs. `240.329 INR/g` for `Naive (t-1)`, a `~1.45%` RMSE improvement) with **`55.590%` directional accuracy** and `1.085%` MAPE.
- In **Walk-Forward monthly retraining**, `Ridge (L2)` beat the Naive baseline on both MAE (`153.171` vs. `153.249`) and RMSE (`239.551` vs. `240.329`) with **`57.143%` directional accuracy**, while `Huber (Robust)` reached **`58.075%` directional accuracy**.
- **Why simpler linear regularization beat deeper models**: Daily financial returns have a low signal-to-noise ratio and heavy tails (`kurtosis = 27.47`). `RobustScaler` + strong L2 shrinkage (`alpha=50.0`) prevents overfitting to noisy extreme days, whereas deeper trees (`XGBoost`, `LightGBM`, `RandomForest`) and `PyTorch GRU` are more sensitive to regime shifts between the calm 2017–2024 training window and the volatile 2025–2026 test window.

---

## 5. Inference & Latest Forecast (`predict_next.py`)

For live forecasting, the winning tabular model (`Ridge (L2)`) is refit on all `2,266` available trading samples (`2017-12-05` through `2026-11-30` → `2026-12-01`) and serialized to `best_gold_model.pkl`.

Its top weighted features by absolute coefficient magnitude are medium-term momentum and mean-reversion indicators (`cum_ret_21d`, `rsi_14`, `cum_ret_63d`, `price_to_sma_200d`, `macd_rel`, `bb_zscore_20`), alongside short-term lagged returns (`log_ret_lag9`, `log_ret_lag2`).

Running `python predict_next.py` on the latest settled trading day (`2026-12-01` at **₹12,455.00/g**) produces:
- **Predicted next trading day log-return**: `+0.1162%`
- **Predicted 24K**: **₹12,469.48/g** (**₹124,694.80/10g**)
- **Predicted 22K**: **₹11,430.36/g**
- **Predicted 18K**: **₹9,352.11/g**
