import pickle
from pathlib import Path
import numpy as np

from train_gold_models import build_features, load_trading_data

BASE = Path(__file__).resolve().parent


def main() -> None:
    with (BASE / "best_gold_model.pkl").open("rb") as f:
        artifact = pickle.load(f)

    raw = load_trading_data(BASE / "gold_india_10y.db")
    feat_df, _ = build_features(raw)
    latest = feat_df.iloc[[-1]]

    X_latest = latest[artifact["feature_cols"]].to_numpy(dtype=np.float64)
    pred_log_ret = float(np.clip(artifact["model"].predict(X_latest)[0], -0.05, 0.05))
    last_date = latest["date"].iloc[0].date()
    last_24k = float(latest["gold_24k_inr_per_g"].iloc[0])

    pred_24k = round(last_24k * np.exp(pred_log_ret), 2)
    pred_22k = round(pred_24k * (22.0 / 24.0), 2)
    pred_18k = round(pred_24k * (18.0 / 24.0), 2)

    print(f"Model: {artifact['model_name']}")
    print(f"Latest trading date : {last_date} (24K = Rs {last_24k:.2f}/g)")
    print(f"Predicted log-return: {pred_log_ret * 100:+.4f}%")
    print(f"Next trading day 24K: Rs {pred_24k:.2f}/g (Rs {pred_24k * 10:.2f}/10g)")
    print(f"Next trading day 22K: Rs {pred_22k:.2f}/g")
    print(f"Next trading day 18K: Rs {pred_18k:.2f}/g")


if __name__ == "__main__":
    main()
