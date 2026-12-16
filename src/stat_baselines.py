"""Serious statistical benchmarks (statsforecast) on the same 3 folds, plus a forecast-value-add table.

Models fit per series on the last 365 days before each window:
- AutoETS (weekly season), the classic exponential-smoothing benchmark
- CrostonOptimized and TSB, built for intermittent demand (many zero days)
- ADIDA (temporal aggregation for intermittent series)
Results are appended to reports/backtest_metrics.csv and data/forecasts.parquet.
"""
import os

import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import ADIDA, TSB, AutoETS, CrostonOptimized

from src.backtest import folds
from src.config import DATA_DIR, HORIZON, LONG_PATH, REPORTS_DIR
from src.wrmsse import wrmsse

HIST_DAYS = 365
NAMES = {"AutoETS": "auto_ets", "CrostonOptimized": "croston", "TSB": "tsb", "ADIDA": "adida"}


def main() -> None:
    long = pd.read_parquet(LONG_PATH, columns=["id", "item_id", "store_id", "dept_id", "d_num", "sales", "sell_price"])
    wide = long.pivot(index="id", columns="d_num", values="sales").astype(float)
    price = long.pivot(index="id", columns="d_num", values="sell_price")
    keys = long.drop_duplicates("id").set_index("id")[["item_id", "store_id", "dept_id"]]
    del long
    rows, fcs = [], []
    for k, start in enumerate(folds()):
        days = list(range(start, start + HORIZON))
        hist = wide.loc[:, (wide.columns < start) & (wide.columns >= start - HIST_DAYS)]
        df = hist.stack().rename("y").reset_index()
        df.columns = ["unique_id", "ds", "y"]
        sf = StatsForecast(models=[AutoETS(season_length=7), CrostonOptimized(), TSB(alpha_d=0.1, alpha_p=0.1), ADIDA()],
                           freq=1, n_jobs=max(1, (os.cpu_count() or 2) - 2))
        f = sf.forecast(df=df, h=HORIZON)
        f = f.reset_index() if "unique_id" not in f.columns else f
        actual = wide.loc[:, days]
        full_hist = wide.loc[:, wide.columns < start]
        price28 = price.loc[:, list(range(start - 28, start))].ffill(axis=1).bfill(axis=1)
        for col, name in NAMES.items():
            p = f.pivot(index="unique_id", columns="ds", values=col).reindex(index=wide.index)
            p.columns = days
            p = p.fillna(0).clip(lower=0)
            score, lvl = wrmsse(full_hist, actual, p, price28, keys)
            err = actual.values - p.values
            rows.append({"fold": k + 1, "window": f"d_{start}-d_{start + HORIZON - 1}", "method": name, "wrmsse": score,
                         "mae": np.abs(err).mean(), "rmse": np.sqrt((err ** 2).mean()), "bias": -err.mean(),
                         **{f"lvl_{a}": b for a, b in lvl.items()}})
            s = p.stack().rename("forecast").reset_index()
            s.columns = ["id", "d_num", "forecast"]
            fcs.append(s.assign(method=name, fold=k + 1))
            print(f"fold {k + 1} {name:<10} WRMSSE {score:.4f} MAE {np.abs(err).mean():.4f}")

    bt = pd.read_csv(REPORTS_DIR / "backtest_metrics.csv")
    bt = pd.concat([bt[~bt.method.isin(NAMES.values())], pd.DataFrame(rows).round(4)], ignore_index=True)
    bt.to_csv(REPORTS_DIR / "backtest_metrics.csv", index=False)
    fc = pd.read_parquet(DATA_DIR / "forecasts.parquet")
    fc = pd.concat([fc[~fc.method.isin(NAMES.values())], pd.concat(fcs)[fc.columns]], ignore_index=True)
    fc.to_parquet(DATA_DIR / "forecasts.parquet", index=False)

    # forecast value add: improvement of each method over the naive benchmark, and LightGBM over the best stat model
    s = bt.groupby("method")[["wrmsse", "mae", "rmse"]].mean()
    s["fva_vs_seasonal_naive_pct"] = 100 * (1 - s.wrmsse / s.loc["seasonal_naive", "wrmsse"])
    best_stat = s.loc[list(NAMES.values()) + ["seasonal_naive", "moving_avg_28"], "wrmsse"].idxmin()
    s["fva_vs_best_stat_pct"] = 100 * (1 - s.wrmsse / s.loc[best_stat, "wrmsse"])
    s = s.sort_values("wrmsse").round(4)
    s.to_csv(REPORTS_DIR / "forecast_value_add.csv")
    s[["wrmsse", "mae", "rmse"]].to_csv(REPORTS_DIR / "backtest_summary.csv")
    print(f"best statistical benchmark: {best_stat}\n{s}")


if __name__ == "__main__":
    main()
