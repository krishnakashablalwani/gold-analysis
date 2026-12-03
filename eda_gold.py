import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

BASE = Path(__file__).resolve().parent
PLOTS_DIR = BASE / "plots"
PLOTS_DIR.mkdir(exist_ok=True)


def main() -> None:
    conn = sqlite3.connect(BASE / "gold_india_10y.db")
    df = pd.read_sql("SELECT * FROM daily_gold_rates ORDER BY date", conn)
    conn.close()

    df["date"] = pd.to_datetime(df["date"])
    td = df[df["is_trading_day"] == 1].copy().reset_index(drop=True)
    td["ret"] = td["gold_24k_inr_per_g"].pct_change()
    td["log_ret"] = np.log(td["gold_24k_inr_per_g"] / td["gold_24k_inr_per_g"].shift(1))
    td["am_pm_ret"] = (td["mcx_pm_inr_per_10g"] - td["mcx_am_inr_per_10g"]) / td["mcx_am_inr_per_10g"]
    td["year"] = td["date"].dt.year
    td["month"] = td["date"].dt.month
    td["dow"] = td["date"].dt.day_name()

    print("=== DATASET OVERVIEW ===")
    print(f"Calendar rows: {len(df)} ({df['date'].min().date()} to {df['date'].max().date()})")
    print(f"Trading rows : {len(td)} ({td['date'].min().date()} to {td['date'].max().date()})")
    print(f"24K Min: Rs {td['gold_24k_inr_per_g'].min():.2f}/g on {td.loc[td['gold_24k_inr_per_g'].idxmin(), 'date'].date()}")
    print(f"24K Max: Rs {td['gold_24k_inr_per_g'].max():.2f}/g on {td.loc[td['gold_24k_inr_per_g'].idxmax(), 'date'].date()}")
    total_mult = td["gold_24k_inr_per_g"].iloc[-1] / td["gold_24k_inr_per_g"].iloc[0]
    cagr = (total_mult ** (1 / 10.0) - 1) * 100
    print(f"10Y Total Return: {(total_mult - 1)*100:.2f}% | 10Y CAGR: {cagr:.2f}%")

    print("\n=== YEAR-BY-YEAR 24K GOLD (INR/g) ===")
    yr = td.groupby("year").agg(
        trading_days=("gold_24k_inr_per_g", "count"),
        open_24k=("gold_24k_inr_per_g", "first"),
        close_24k=("gold_24k_inr_per_g", "last"),
        min_24k=("gold_24k_inr_per_g", "min"),
        max_24k=("gold_24k_inr_per_g", "max"),
        ann_vol_pct=("log_ret", lambda s: s.std() * np.sqrt(252) * 100),
    )
    yr["yoy_pct"] = (yr["close_24k"] / yr["open_24k"] - 1) * 100
    print(yr.round(2).to_string())

    r = td["log_ret"].dropna()
    print("\n=== DAILY LOG-RETURN DISTRIBUTION (TRADING DAYS) ===")
    print(f"Mean: {r.mean()*100:.4f}% | Median: {r.median()*100:.4f}% | Std: {r.std()*100:.4f}%")
    print(f"Skew: {r.skew():.3f} | Excess Kurtosis: {r.kurt():.3f}")
    print(f"Best day: {r.max()*100:.2f}% ({td.loc[r.idxmax(), 'date'].date()}) | Worst day: {r.min()*100:.2f}% ({td.loc[r.idxmin(), 'date'].date()})")
    print("Positive days pct:", round((r > 0).mean() * 100, 2))
    print("Lag autocorrelations (1..10):", [round(float(r.autocorr(lag=k)), 4) for k in range(1, 11)])
    print("Squared-return autocorr (1..5):", [round(float((r**2).autocorr(lag=k)), 4) for k in range(1, 6)])
    print("Corr(am_pm_ret_t, next_ret):", round(float(td["am_pm_ret"].corr(td["ret"].shift(-1))), 4))

    print("\n=== MONTHLY SEASONALITY (AVG MONTHLY RETURN %) ===")
    monthly = td.set_index("date")["gold_24k_inr_per_g"].resample("ME").last().pct_change().dropna()
    m_stats = monthly.groupby(monthly.index.month).agg(["count", "mean", lambda s: (s > 0).mean() * 100])
    m_stats.columns = ["years", "avg_ret", "win_rate_pct"]
    m_stats["avg_ret_pct"] = m_stats["avg_ret"] * 100
    print(m_stats[["years", "avg_ret_pct", "win_rate_pct"]].round(2).to_string())

    sns.set_theme(style="whitegrid")

    def save_fig(filename: str) -> None:
        plt.tight_layout()
        out_path = PLOTS_DIR / filename
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"Saved EDA plot: {out_path}")

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(td["date"], td["gold_24k_inr_per_g"], label="24K (INR/g)", color="#C59B27", lw=1.5)
    ax.plot(td["date"], td["gold_24k_inr_per_g"].rolling(50).mean(), label="50D SMA", color="#1f4e79", lw=1.1, alpha=0.85)
    ax.plot(td["date"], td["gold_24k_inr_per_g"].rolling(200).mean(), label="200D SMA", color="#a61c00", lw=1.2, alpha=0.85)
    ax.set_title("India 24K Gold Price (10-Year Trend & Moving Averages)")
    ax.set_xlabel("Date")
    ax.set_ylabel("INR / gram")
    ax.legend()
    save_fig("eda_1_price_trend.png")

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.hist(r * 100, bins=70, color="#2b6cb0", alpha=0.85, edgecolor="white")
    ax.axvline(0, color="black", lw=1, ls="--")
    ax.set_title("Daily Trading Log-Return Distribution (10 Years, %)")
    ax.set_xlabel("Daily Log Return (%)")
    ax.set_ylabel("Frequency")
    save_fig("eda_2_return_distribution.png")

    fig, ax = plt.subplots(figsize=(11, 5.5))
    roll_vol = td["log_ret"].rolling(30).std() * np.sqrt(252) * 100
    ax.plot(td["date"], roll_vol, color="#805ad5", lw=1.3)
    ax.set_title("30-Day Rolling Annualized Volatility (10 Years, %)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Annualized Volatility (%)")
    save_fig("eda_3_rolling_volatility.png")

    fig, ax = plt.subplots(figsize=(10, 5.5))
    colors = ["#2f855a" if v >= 0 else "#c53030" for v in m_stats["avg_ret_pct"]]
    ax.bar(m_stats.index, m_stats["avg_ret_pct"], color=colors)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(1, 13))
    ax.set_title("Average Monthly Return by Calendar Month (10 Years, %)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Avg Monthly Return (%)")
    save_fig("eda_4_monthly_seasonality.png")


if __name__ == "__main__":
    main()
