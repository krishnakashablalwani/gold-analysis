# India 10-Year Daily Gold Price Database & ML Forecasting Pipeline

A self-contained data pipeline, exploratory analysis suite, and internal-only machine learning forecasting system for Indian gold prices (`24K`, `22K`, and `18K` in INR per gram) spanning 10 years (`2016-12-02` to `2026-12-02`).

## Project Structure

| File | Purpose |
|---|---|
| `build_gold_database.py` | Fetches 10 years of daily MCX India 24K gold prices from World Gold Council (`fsapi.gold.org`) and exports CSV + SQLite |
| `gold_india_10y_daily.csv` | Continuous 10-year daily dataset (`3,653` calendar rows, `2,551` MCX trading days) |
| `gold_india_10y.db` | SQLite database containing `daily_gold_rates` and `metadata` tables |
| `eda_gold.py` | Computes 10-year summary statistics, yearly breakdown, return moments, seasonality, and generates 4 EDA plots |
| `train_gold_models.py` | Engineers strictly internal price/date features, benchmarks 8 models/baselines chronologically, saves `best_gold_model.pkl` & `model_summary.json` |
| `predict_next.py` | Loads `best_gold_model.pkl` and outputs the next trading day's predicted `24K`, `22K`, and `18K` rates |
| `best_gold_model.pkl` | Serialized production `Ridge (L2)` pipeline trained on all usable samples |
| `model_summary.json` | Validation, holdout test, and walk-forward metrics plus the latest forecast |
| `plots/` | 4 separate 10-year EDA charts (`eda_1`–`eda_4`) and `model_benchmark.png` |
| `EXPLANATION.md` | Detailed technical walkthrough of the dataset, statistical findings, features, and ML methodology |

## Requirements

- Python `3.10+`
- Packages: `requests`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `xgboost`, `lightgbm`, `torch`, `matplotlib`, `seaborn`

Install dependencies if needed:

```bash
pip install requests numpy pandas scipy scikit-learn xgboost lightgbm torch matplotlib seaborn
```

## Usage

### 1. Build or Refresh the 10-Year Database

```bash
python build_gold_database.py
```

Outputs `gold_india_10y_daily.csv` and `gold_india_10y.db`.

### 2. Run Exploratory Data Analysis

```bash
python eda_gold.py
```

Prints 10-year return/volatility/seasonality statistics and writes 4 charts to `plots/`:
- `plots/eda_1_price_trend.png`
- `plots/eda_2_return_distribution.png`
- `plots/eda_3_rolling_volatility.png`
- `plots/eda_4_monthly_seasonality.png`

### 3. Train & Benchmark ML Models

```bash
python train_gold_models.py
```

Trains and evaluates baselines (`Naive (t-1)`, `Drift RW`), linear models (`Ridge (L2)`, `Huber (Robust)`), tree ensembles (`RandomForest`, `XGBoost`, `LightGBM`), and a sequence neural network (`PyTorch GRU`), then exports `best_gold_model.pkl`, `model_summary.json`, and `plots/model_benchmark.png`.

### 4. Predict the Next Trading Day

```bash
python predict_next.py
```

Outputs the predicted next-trading-day log-return and reconstructed `24K`, `22K`, and `18K` prices in INR/g.

## Database Schema (`gold_india_10y.db`)

### Table: `daily_gold_rates`

| Column | Type | Description |
|---|---|---|
| `date` | `TEXT PRIMARY KEY` | Calendar date (`YYYY-MM-DD`) from `2016-12-02` to `2026-12-02` |
| `gold_24k_inr_per_g` | `REAL NOT NULL` | 24K (999) gold price in INR per gram |
| `gold_22k_inr_per_g` | `REAL NOT NULL` | 22K gold price in INR per gram (`24k * 22 / 24`) |
| `gold_18k_inr_per_g` | `REAL NOT NULL` | 18K gold price in INR per gram (`24k * 18 / 24`) |
| `gold_24k_inr_per_10g` | `REAL NOT NULL` | 24K gold price in INR per 10 grams |
| `mcx_am_inr_per_10g` | `REAL` | Raw MCX AM session quote (nullable on holidays/missing AM days) |
| `mcx_pm_inr_per_10g` | `REAL` | Raw MCX PM session settlement (nullable on non-trading days) |
| `is_trading_day` | `INTEGER NOT NULL` | `1` for actual MCX trading days (`2,551`), `0` for forward-filled non-trading days (`1,102`) |
| `source` | `TEXT NOT NULL` | `wgc_mcx_pm`, `wgc_mcx_am`, or `forward_fill` |

### Table: `metadata`

Key-value pairs documenting benchmark provenance, currency, date coverage, purity formulas, and non-trading-day handling.

## Scope & Limitations

- **Domestic Benchmark Basis**: Prices track MCX India 24K (999) settlements in INR, which already reflect Indian import duties and USD/INR movements, but **exclude** the 3% retail GST and city-specific jeweller making/premium spreads.
- **Internal-Only Modeling**: Predictions rely strictly on historical price and calendar features without external macro, FX, or global spot feeds. Short-horizon financial returns are noisy; the model provides modest risk-adjusted edge over a random walk rather than certainty.
