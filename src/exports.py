"""Power BI-ready star schema (CSV) for the final backtest window."""
import pandas as pd

from src.config import DATA_DIR, EXPORTS_DIR, LONG_PATH, N_FOLDS, REPORTS_DIR


def main() -> None:
    fc = pd.read_parquet(DATA_DIR / "forecasts.parquet")
    fc = fc[fc.fold == N_FOLDS]
    long = pd.read_parquet(LONG_PATH)
    days = fc.d_num.unique()
    win = long[long.d_num.isin(days)]

    wide = fc.pivot_table(index=["id", "d_num"], columns="method", values="forecast").reset_index()
    fact = win[["id", "d_num", "sales", "sell_price"]].merge(wide, on=["id", "d_num"])
    fact = fact.rename(columns={"sales": "actual_units"})
    fact["date_key"] = fact["d_num"]

    dim_item = long.drop_duplicates("id")[["id", "item_id", "dept_id", "store_id"]]
    dim_date = long.drop_duplicates("d_num")[["d_num", "date", "wday", "month", "year", "event_name_1",
                                              "event_type_1", "snap"]].rename(columns={"d_num": "date_key"})
    fact.round(3).to_csv(EXPORTS_DIR / "fact_daily_forecast.csv", index=False)
    dim_item.to_csv(EXPORTS_DIR / "dim_item_store.csv", index=False)
    dim_date[dim_date.date_key >= 1000].to_csv(EXPORTS_DIR / "dim_date.csv", index=False)
    # store x day history for trend visuals (small)
    hist = long[long.d_num >= 1500].groupby(["store_id", "dept_id", "d_num"], observed=True)["sales"].sum().reset_index()
    hist.to_csv(EXPORTS_DIR / "fact_store_dept_daily_sales.csv", index=False)
    for f in ["backtest_metrics.csv", "inventory_simulation.csv"]:
        pd.read_csv(REPORTS_DIR / f).to_csv(EXPORTS_DIR / f, index=False)
    print(f"exports: fact_daily_forecast {len(fact):,} rows, dim_item_store {len(dim_item):,}")


if __name__ == "__main__":
    main()
