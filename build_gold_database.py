import csv
import datetime as dt
import sqlite3
from pathlib import Path
import requests

START_DATE = dt.date(2016, 12, 2)
END_DATE = dt.date(2026, 12, 2)
WGC_URL = "https://fsapi.gold.org/api/goldprice/v13/chart/main"
HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.gold.org/"}


def fetch_wgc_mcx_series(start_year: int, end_year: int) -> tuple[dict[dt.date, float], dict[dt.date, float]]:
    am_map: dict[dt.date, float] = {}
    pm_map: dict[dt.date, float] = {}

    for year in range(start_year, end_year + 1):
        params = {"startDate": f"{year}-01-01", "endDate": f"{year}-12-31"}
        resp = requests.get(WGC_URL, params=params, headers=HEADERS, timeout=20)
        resp.raise_for_status()
        chart = resp.json().get("chartData", {})

        for ts_ms, val in chart.get("mcx_am_inr", []):
            day = dt.datetime.utcfromtimestamp(ts_ms / 1000.0).date()
            am_map[day] = float(val)
        for ts_ms, val in chart.get("mcx_pm_inr", []):
            day = dt.datetime.utcfromtimestamp(ts_ms / 1000.0).date()
            pm_map[day] = float(val)

    return am_map, pm_map


def build_daily_rows(
    start_date: dt.date,
    end_date: dt.date,
    am_map: dict[dt.date, float],
    pm_map: dict[dt.date, float],
) -> list[dict]:
    rows: list[dict] = []
    last_24k_10g: float | None = None
    cur = start_date

    while cur <= end_date:
        am_val = am_map.get(cur)
        pm_val = pm_map.get(cur)

        if pm_val is not None:
            price_24k_10g = pm_val
            is_trading_day = 1
            source = "wgc_mcx_pm"
        elif am_val is not None:
            price_24k_10g = am_val
            is_trading_day = 1
            source = "wgc_mcx_am"
        else:
            if last_24k_10g is None:
                raise RuntimeError(f"No prior price available to forward-fill {cur}")
            price_24k_10g = last_24k_10g
            is_trading_day = 0
            source = "forward_fill"

        last_24k_10g = price_24k_10g
        p24_g = round(price_24k_10g / 10.0, 2)
        p22_g = round(p24_g * (22.0 / 24.0), 2)
        p18_g = round(p24_g * (18.0 / 24.0), 2)

        rows.append(
            {
                "date": cur.isoformat(),
                "gold_24k_inr_per_g": p24_g,
                "gold_22k_inr_per_g": p22_g,
                "gold_18k_inr_per_g": p18_g,
                "gold_24k_inr_per_10g": round(price_24k_10g, 2),
                "mcx_am_inr_per_10g": round(am_val, 2) if am_val is not None else None,
                "mcx_pm_inr_per_10g": round(pm_val, 2) if pm_val is not None else None,
                "is_trading_day": is_trading_day,
                "source": source,
            }
        )
        cur += dt.timedelta(days=1)

    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_sqlite(rows: list[dict], path: Path) -> None:
    if path.exists():
        path.unlink()

    conn = sqlite3.connect(path)
    try:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE daily_gold_rates (
                date TEXT PRIMARY KEY,
                gold_24k_inr_per_g REAL NOT NULL,
                gold_22k_inr_per_g REAL NOT NULL,
                gold_18k_inr_per_g REAL NOT NULL,
                gold_24k_inr_per_10g REAL NOT NULL,
                mcx_am_inr_per_10g REAL,
                mcx_pm_inr_per_10g REAL,
                is_trading_day INTEGER NOT NULL,
                source TEXT NOT NULL
            )
            """
        )
        cur.execute("CREATE INDEX idx_daily_gold_trading ON daily_gold_rates(is_trading_day)")

        cur.executemany(
            """
            INSERT INTO daily_gold_rates (
                date, gold_24k_inr_per_g, gold_22k_inr_per_g, gold_18k_inr_per_g,
                gold_24k_inr_per_10g, mcx_am_inr_per_10g, mcx_pm_inr_per_10g,
                is_trading_day, source
            ) VALUES (
                :date, :gold_24k_inr_per_g, :gold_22k_inr_per_g, :gold_18k_inr_per_g,
                :gold_24k_inr_per_10g, :mcx_am_inr_per_10g, :mcx_pm_inr_per_10g,
                :is_trading_day, :source
            )
            """,
            rows,
        )

        cur.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        meta = [
            ("benchmark", "MCX India Gold (24K / 999 purity) via World Gold Council fsapi.gold.org"),
            ("currency", "INR"),
            ("start_date", rows[0]["date"]),
            ("end_date", rows[-1]["date"]),
            ("total_days", str(len(rows))),
            ("trading_days", str(sum(r["is_trading_day"] for r in rows))),
            ("purity_formula_22k", "24k * (22 / 24)"),
            ("purity_formula_18k", "24k * (18 / 24)"),
            ("non_trading_day_handling", "Forward-filled from previous MCX trading day (is_trading_day = 0)"),
            ("notes", "MCX India spot/benchmark price reflects Indian import duty and INR/USD, excluding 3% retail GST and city-specific jeweller premiums."),
        ]
        cur.executemany("INSERT INTO metadata (key, value) VALUES (?, ?)", meta)
        conn.commit()
    finally:
        conn.close()


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    am_map, pm_map = fetch_wgc_mcx_series(START_DATE.year, END_DATE.year)
    rows = build_daily_rows(START_DATE, END_DATE, am_map, pm_map)

    csv_path = out_dir / "gold_india_10y_daily.csv"
    db_path = out_dir / "gold_india_10y.db"
    write_csv(rows, csv_path)
    write_sqlite(rows, db_path)

    trading_days = sum(r["is_trading_day"] for r in rows)
    print(f"Saved {len(rows)} daily rows ({trading_days} MCX trading days) from {rows[0]['date']} to {rows[-1]['date']}")
    print(f"CSV: {csv_path}")
    print(f"DB : {db_path}")


if __name__ == "__main__":
    main()
