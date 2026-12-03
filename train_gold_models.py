from __future__ import annotations

import json
import pickle
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from xgboost import XGBRegressor

BASE = Path(__file__).resolve().parent
PLOTS_DIR = BASE / "plots"
PLOTS_DIR.mkdir(exist_ok=True)
SEED = 42


def load_trading_data(db_path: Path) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM daily_gold_rates WHERE is_trading_day = 1 ORDER BY date", conn)
    conn.close()
    df["date"] = pd.to_datetime(df["date"])
    return df.reset_index(drop=True)


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / period, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    out = df.copy()
    p = out["gold_24k_inr_per_g"].astype(float)
    am = out["mcx_am_inr_per_10g"].fillna(out["mcx_pm_inr_per_10g"]).astype(float) / 10.0

    log_ret = np.log(p / p.shift(1))
    out["log_ret_1"] = log_ret
    for lag in range(2, 11):
        out[f"log_ret_lag{lag}"] = log_ret.shift(lag - 1)

    for w in (5, 10, 21, 63):
        out[f"cum_ret_{w}d"] = np.log(p / p.shift(w))
        sma = p.rolling(w).mean()
        out[f"price_to_sma_{w}d"] = (p / sma) - 1.0

    sma200 = p.rolling(200).mean()
    out["price_to_sma_200d"] = (p / sma200) - 1.0

    ema12 = p.ewm(span=12, adjust=False).mean()
    ema26 = p.ewm(span=26, adjust=False).mean()
    out["macd_rel"] = (ema12 / ema26) - 1.0
    out["rsi_14"] = compute_rsi(p, 14) / 100.0

    roll20_mean = p.rolling(20).mean()
    roll20_std = p.rolling(20).std().replace(0.0, np.nan)
    out["bb_zscore_20"] = (p - roll20_mean) / roll20_std
    out["dist_high_20d"] = (p / p.rolling(20).max()) - 1.0
    out["dist_low_20d"] = (p / p.rolling(20).min()) - 1.0
    out["dist_high_252d"] = (p / p.rolling(252).max()) - 1.0

    for w in (5, 21, 63):
        out[f"vol_{w}d"] = log_ret.rolling(w).std()
    out["vol_ratio_5_21"] = out["vol_5d"] / out["vol_21d"].replace(0.0, np.nan)

    out["am_pm_ret"] = np.log(p / am)
    out["am_pm_ret_lag1"] = out["am_pm_ret"].shift(1)
    out["overnight_ret"] = np.log(am / p.shift(1))
    out["has_am_quote"] = df["mcx_am_inr_per_10g"].notna().astype(float)

    out["days_since_prev"] = out["date"].diff().dt.days.fillna(1.0)
    dow = out["date"].dt.dayofweek
    month = out["date"].dt.month
    out["dow_sin"] = np.sin(2 * np.pi * dow / 5.0)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 5.0)
    out["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * month / 12.0)

    out["target_next_log_ret"] = log_ret.shift(-1)
    out["target_next_price"] = p.shift(-1)
    out["next_date"] = out["date"].shift(-1)

    exclude = {
        "date", "gold_24k_inr_per_g", "gold_22k_inr_per_g", "gold_18k_inr_per_g",
        "gold_24k_inr_per_10g", "mcx_am_inr_per_10g", "mcx_pm_inr_per_10g",
        "is_trading_day", "source", "target_next_log_ret", "target_next_price", "next_date",
    }
    feature_cols = [c for c in out.columns if c not in exclude]
    return out, feature_cols


def evaluate_predictions(y_true_price: np.ndarray, y_pred_price: np.ndarray, prev_price: np.ndarray) -> dict[str, float]:
    mae = float(mean_absolute_error(y_true_price, y_pred_price))
    rmse = float(root_mean_squared_error(y_true_price, y_pred_price))
    mape = float(mean_absolute_percentage_error(y_true_price, y_pred_price) * 100.0)

    true_dir = np.sign(y_true_price - prev_price)
    pred_dir = np.sign(y_pred_price - prev_price)
    mask = true_dir != 0
    dir_acc = float((true_dir[mask] == pred_dir[mask]).mean() * 100.0) if mask.any() else 0.0
    return {"MAE": mae, "RMSE": rmse, "MAPE_pct": mape, "DirAcc_pct": dir_acc}


class ReturnGRU(nn.Module):
    def __init__(self, n_features: int, hidden_size: int = 32) -> None:
        super().__init__()
        self.gru = nn.GRU(n_features, hidden_size, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(hidden_size, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def train_predict_gru(
    X_all: np.ndarray,
    y_all: np.ndarray,
    train_end: int,
    val_end: int,
    seq_len: int = 20,
    epochs: int = 35,
) -> tuple[np.ndarray, np.ndarray, float]:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    mean = X_all[:train_end].mean(axis=0, keepdims=True)
    std = X_all[:train_end].std(axis=0, keepdims=True) + 1e-8
    X_norm = np.clip((X_all - mean) / std, -8.0, 8.0)

    seqs, targets, idx_map = [], [], []
    for i in range(seq_len - 1, len(X_norm)):
        seqs.append(X_norm[i - seq_len + 1 : i + 1])
        targets.append(y_all[i])
        idx_map.append(i)
    seqs = np.asarray(seqs, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.float32)
    idx_map = np.asarray(idx_map)

    tr_mask = idx_map < train_end
    va_mask = (idx_map >= train_end) & (idx_map < val_end)
    te_mask = idx_map >= val_end

    X_tr, y_tr = torch.from_numpy(seqs[tr_mask]), torch.from_numpy(targets[tr_mask])
    X_va, y_va = torch.from_numpy(seqs[va_mask]), torch.from_numpy(targets[va_mask])
    X_te = torch.from_numpy(seqs[te_mask])

    model = ReturnGRU(X_all.shape[1], hidden_size=32)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    loss_fn = nn.HuberLoss(delta=0.01)

    best_loss = float("inf")
    best_state = None
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(X_tr))
        for b in range(0, len(X_tr), 64):
            idx = perm[b : b + 64]
            opt.zero_grad()
            loss = loss_fn(model(X_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            va_loss = float(loss_fn(model(X_va), y_va).item())
        if va_loss < best_loss:
            best_loss = va_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_pred = model(X_va).numpy()
        test_pred = model(X_te).numpy()
        next_pred = float(model(torch.from_numpy(X_norm[-seq_len:][None, :, :].astype(np.float32))).item())
    return val_pred, test_pred, next_pred


def make_models() -> dict[str, object]:
    return {
        "Ridge (L2)": Pipeline([("scaler", RobustScaler()), ("reg", Ridge(alpha=50.0))]),
        "Huber (Robust)": Pipeline([("scaler", RobustScaler()), ("reg", HuberRegressor(alpha=10.0, max_iter=2000))]),
        "RandomForest": RandomForestRegressor(
            n_estimators=300, max_depth=5, min_samples_leaf=20, max_features=0.6, random_state=SEED, n_jobs=-1
        ),
        "XGBoost": XGBRegressor(
            n_estimators=250, max_depth=3, learning_rate=0.02, subsample=0.8, colsample_bytree=0.7,
            reg_lambda=10.0, reg_alpha=0.05, random_state=SEED, n_jobs=-1, verbosity=0,
        ),
        "LightGBM": LGBMRegressor(
            n_estimators=250, max_depth=3, num_leaves=7, learning_rate=0.02, subsample=0.8,
            colsample_bytree=0.7, reg_lambda=10.0, min_child_samples=25, random_state=SEED, verbose=-1, n_jobs=-1,
        ),
    }


def walk_forward_eval(
    X: np.ndarray,
    y: np.ndarray,
    prev_p: np.ndarray,
    true_p: np.ndarray,
    start_idx: int,
    step: int = 21,
) -> dict[str, dict[str, float]]:
    preds_map: dict[str, list[float]] = {"Naive": [], "Ridge (L2)": [], "Huber (Robust)": [], "LightGBM": []}
    for i in range(start_idx, len(X), step):
        end = min(i + step, len(X))
        X_tr, y_tr = X[:i], y[:i]
        X_te = X[i:end]

        preds_map["Naive"].extend(prev_p[i:end].tolist())

        for name, factory in [
            ("Ridge (L2)", lambda: Pipeline([("scaler", RobustScaler()), ("reg", Ridge(alpha=50.0))])),
            ("Huber (Robust)", lambda: Pipeline([("scaler", RobustScaler()), ("reg", HuberRegressor(alpha=10.0, max_iter=2000))])),
            ("LightGBM", lambda: LGBMRegressor(
                n_estimators=200, max_depth=3, num_leaves=7, learning_rate=0.02,
                subsample=0.8, colsample_bytree=0.7, reg_lambda=10.0, min_child_samples=25,
                random_state=SEED, verbose=-1, n_jobs=-1,
            )),
        ]:
            m = factory()
            m.fit(X_tr, y_tr)
            r_hat = np.clip(m.predict(X_te), -0.05, 0.05)
            p_hat = prev_p[i:end] * np.exp(r_hat)
            preds_map[name].extend(p_hat.tolist())

    y_true = true_p[start_idx:]
    p_prev = prev_p[start_idx:]
    return {k: evaluate_predictions(y_true, np.asarray(v), p_prev) for k, v in preds_map.items()}


def plot_results(test_dates, true_p, preds_dict, bench_df, best_name: str) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(13, 9), gridspec_kw={"height_ratios": [1.4, 1]})

    ax = axes[0]
    ax.plot(test_dates, true_p, label="Actual 24K (INR/g)", color="#111827", lw=1.8)
    ax.plot(test_dates, preds_dict[best_name], label=f"{best_name} Prediction", color="#C59B27", lw=1.3, alpha=0.9)
    ax.plot(test_dates, preds_dict["Naive (t-1)"], label="Naive (t-1)", color="#6b7280", lw=1.0, ls="--", alpha=0.7)
    ax.set_title(f"Holdout Test Forecast vs Actual 24K Gold ({test_dates.iloc[0].date()} to {test_dates.iloc[-1].date()})")
    ax.set_ylabel("INR / gram")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax2 = axes[1]
    order = bench_df.sort_values("RMSE")
    colors = ["#2b6cb0" if "Naive" not in n and "Drift" not in n else "#718096" for n in order.index]
    ax2.barh(order.index, order["RMSE"], color=colors)
    ax2.set_title("Holdout Test RMSE Comparison (INR/g, lower is better)")
    ax2.set_xlabel("RMSE (INR/g)")
    for idx, val in enumerate(order["RMSE"]):
        ax2.text(val + 1.0, idx, f"{val:.2f}", va="center", fontsize=9)
    ax2.invert_yaxis()
    ax2.grid(True, axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "model_benchmark.png", dpi=150)
    plt.close()


def main() -> None:
    raw = load_trading_data(BASE / "gold_india_10y.db")
    feat_df, feature_cols = build_features(raw)

    latest_row = feat_df.iloc[[-1]].copy()
    model_df = feat_df.dropna(subset=feature_cols + ["target_next_log_ret", "target_next_price"]).reset_index(drop=True)

    n = len(model_df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    X = model_df[feature_cols].to_numpy(dtype=np.float64)
    y = model_df["target_next_log_ret"].to_numpy(dtype=np.float64)
    prev_p = model_df["gold_24k_inr_per_g"].to_numpy(dtype=np.float64)
    true_p = model_df["target_next_price"].to_numpy(dtype=np.float64)

    X_tr, y_tr = X[:train_end], y[:train_end]
    X_va, y_va = X[train_end:val_end], y[train_end:val_end]
    X_te = X[val_end:]

    print(f"Usable samples: {n} | Train: {train_end} ({model_df['date'].iloc[0].date()}..{model_df['date'].iloc[train_end-1].date()})")
    print(f"Val: {val_end - train_end} ({model_df['date'].iloc[train_end].date()}..{model_df['date'].iloc[val_end-1].date()})")
    print(f"Test: {n - val_end} ({model_df['date'].iloc[val_end].date()}..{model_df['date'].iloc[-1].date()})")

    val_results, test_results, test_preds = {}, {}, {}

    val_results["Naive (t-1)"] = evaluate_predictions(true_p[train_end:val_end], prev_p[train_end:val_end], prev_p[train_end:val_end])
    test_preds["Naive (t-1)"] = prev_p[val_end:]
    test_results["Naive (t-1)"] = evaluate_predictions(true_p[val_end:], test_preds["Naive (t-1)"], prev_p[val_end:])

    drift = float(y_tr.mean())
    val_results["Drift RW"] = evaluate_predictions(true_p[train_end:val_end], prev_p[train_end:val_end] * np.exp(drift), prev_p[train_end:val_end])
    test_preds["Drift RW"] = prev_p[val_end:] * np.exp(drift)
    test_results["Drift RW"] = evaluate_predictions(true_p[val_end:], test_preds["Drift RW"], prev_p[val_end:])

    candidates = make_models()
    for name, model in candidates.items():
        model.fit(X_tr, y_tr)
        r_va = np.clip(model.predict(X_va), -0.05, 0.05)
        r_te = np.clip(model.predict(X_te), -0.05, 0.05)
        val_results[name] = evaluate_predictions(true_p[train_end:val_end], prev_p[train_end:val_end] * np.exp(r_va), prev_p[train_end:val_end])
        test_preds[name] = prev_p[val_end:] * np.exp(r_te)
        test_results[name] = evaluate_predictions(true_p[val_end:], test_preds[name], prev_p[val_end:])

    gru_va_r, gru_te_r, _ = train_predict_gru(X, y, train_end, val_end, seq_len=20)
    val_results["PyTorch GRU"] = evaluate_predictions(true_p[train_end:val_end], prev_p[train_end:val_end] * np.exp(np.clip(gru_va_r, -0.05, 0.05)), prev_p[train_end:val_end])
    test_preds["PyTorch GRU"] = prev_p[val_end:] * np.exp(np.clip(gru_te_r, -0.05, 0.05))
    test_results["PyTorch GRU"] = evaluate_predictions(true_p[val_end:], test_preds["PyTorch GRU"], prev_p[val_end:])

    val_df = pd.DataFrame(val_results).T.sort_values("RMSE")
    test_df = pd.DataFrame(test_results).T.sort_values("RMSE")
    print("\n=== VALIDATION SET BENCHMARK ===")
    print(val_df.round(3).to_string())
    print("\n=== HOLDOUT TEST SET BENCHMARK ===")
    print(test_df.round(3).to_string())

    wf_df = pd.DataFrame(walk_forward_eval(X, y, prev_p, true_p, start_idx=val_end, step=21)).T.sort_values("RMSE")
    print("\n=== WALK-FORWARD (MONTHLY RETRAIN) ON TEST ===")
    print(wf_df.round(3).to_string())

    ml_val = val_df.drop(index=[k for k in ("Naive (t-1)", "Drift RW") if k in val_df.index]).copy()
    ml_val["comp_rank"] = (
        ml_val["MAE"].rank(ascending=True)
        + ml_val["RMSE"].rank(ascending=True)
        + ml_val["DirAcc_pct"].rank(ascending=False)
    ) / 3.0
    best_name = str(ml_val.sort_values("comp_rank").index[0])
    print(f"\nBest validated ML model (by Val MAE/RMSE/DirAcc composite rank): {best_name}")

    if best_name in candidates:
        best_save_name = best_name
    else:
        best_save_name = str(ml_val.drop(index=["PyTorch GRU"], errors="ignore").sort_values("comp_rank").index[0])
    final_model = make_models()[best_save_name]

    final_model.fit(X, y)
    X_latest = latest_row[feature_cols].to_numpy(dtype=np.float64)
    pred_log_ret = float(np.clip(final_model.predict(X_latest)[0], -0.05, 0.05))
    last_date = latest_row["date"].iloc[0].date()
    last_24k = float(latest_row["gold_24k_inr_per_g"].iloc[0])
    pred_24k = round(last_24k * np.exp(pred_log_ret), 2)
    pred_22k = round(pred_24k * (22.0 / 24.0), 2)
    pred_18k = round(pred_24k * (18.0 / 24.0), 2)

    print(f"\n=== NEXT TRADING DAY PREDICTION (using {best_save_name}) ===")
    print(f"Last observed trading day: {last_date} | 24K = Rs {last_24k:.2f}/g")
    print(f"Predicted next log-return: {pred_log_ret*100:+.4f}%")
    print(f"Predicted Next 24K: Rs {pred_24k:.2f}/g (Rs {pred_24k*10:.2f}/10g)")
    print(f"Predicted Next 22K: Rs {pred_22k:.2f}/g")
    print(f"Predicted Next 18K: Rs {pred_18k:.2f}/g")

    if hasattr(final_model, "named_steps") and hasattr(final_model.named_steps["reg"], "coef_"):
        coefs = pd.Series(final_model.named_steps["reg"].coef_, index=feature_cols).abs().sort_values(ascending=False)
        print("\nTop 10 features (|coef|):")
        print(coefs.head(10).round(6).to_string())
    elif hasattr(final_model, "feature_importances_"):
        imps = pd.Series(final_model.feature_importances_, index=feature_cols).sort_values(ascending=False)
        print("\nTop 10 features (importance):")
        print(imps.head(10).round(4).to_string())

    plot_results(model_df["date"].iloc[val_end:], true_p[val_end:], test_preds, test_df, best_save_name)

    artifact = {
        "model_name": best_save_name,
        "model": final_model,
        "feature_cols": feature_cols,
        "trained_through_date": str(last_date),
        "last_24k_inr_per_g": last_24k,
        "next_pred_log_ret": pred_log_ret,
        "next_pred_24k_inr_per_g": pred_24k,
        "next_pred_22k_inr_per_g": pred_22k,
        "next_pred_18k_inr_per_g": pred_18k,
    }
    with (BASE / "best_gold_model.pkl").open("wb") as f:
        pickle.dump(artifact, f)

    summary = {
        "val_benchmark": val_df.round(4).to_dict(orient="index"),
        "test_benchmark": test_df.round(4).to_dict(orient="index"),
        "walk_forward_benchmark": wf_df.round(4).to_dict(orient="index"),
        "selected_model": best_save_name,
        "last_observed_date": str(last_date),
        "last_24k_inr_per_g": last_24k,
        "predicted_next_log_ret_pct": round(pred_log_ret * 100, 4),
        "predicted_next_24k_inr_per_g": pred_24k,
        "predicted_next_22k_inr_per_g": pred_22k,
        "predicted_next_18k_inr_per_g": pred_18k,
    }
    (BASE / "model_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved model: {BASE / 'best_gold_model.pkl'}")
    print(f"Saved summary: {BASE / 'model_summary.json'}")
    print(f"Saved plot: {PLOTS_DIR / 'model_benchmark.png'}")


if __name__ == "__main__":
    main()
