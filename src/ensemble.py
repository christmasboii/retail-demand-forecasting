"""Simple average of LightGBM and AutoETS forecasts (no tuning: fixed 50/50 weights)."""
import numpy as np
import pandas as pd

from src.backtest import folds
from src.config import DATA_DIR, HORIZON, LONG_PATH, REPORTS_DIR
from src.wrmsse import wrmsse


def main() -> None:
    long = pd.read_parquet(LONG_PATH, columns=["id", "item_id", "store_id", "dept_id", "d_num", "sales", "sell_price"])
    wide = long.pivot(index="id", columns="d_num", values="sales").astype(float)
    price = long.pivot(index="id", columns="d_num", values="sell_price")
    keys = long.drop_duplicates("id").set_index("id")[["item_id", "store_id", "dept_id"]]
    fc = pd.read_parquet(DATA_DIR / "forecasts.parquet")
    fc = fc[~fc.method.eq("ensemble_lgbm_ets")]
    rows, new = [], []
    for k, start in enumerate(folds()):
        days = list(range(start, start + HORIZON))
        f = fc[fc.fold == k + 1]
        a = f[f.method == "lightgbm"].pivot(index="id", columns="d_num", values="forecast").reindex(wide.index)[days]
        b = f[f.method == "auto_ets"].pivot(index="id", columns="d_num", values="forecast").reindex(wide.index)[days]
        p = (a + b) / 2
        actual = wide.loc[:, days]
        price28 = price.loc[:, list(range(start - 28, start))].ffill(axis=1).bfill(axis=1)
        s, lvl = wrmsse(wide.loc[:, wide.columns < start], actual, p, price28, keys)
        err = actual.values - p.values
        rows.append({"fold": k + 1, "window": f"d_{start}-d_{start + HORIZON - 1}", "method": "ensemble_lgbm_ets", "wrmsse": s,
                     "mae": np.abs(err).mean(), "rmse": np.sqrt((err ** 2).mean()), "bias": -err.mean(),
                     **{f"lvl_{x}": y for x, y in lvl.items()}})
        st = p.stack().rename("forecast").reset_index()
        st.columns = ["id", "d_num", "forecast"]
        new.append(st.assign(method="ensemble_lgbm_ets", fold=k + 1))
        print(f"fold {k + 1} ensemble WRMSSE {s:.4f}")
    bt = pd.read_csv(REPORTS_DIR / "backtest_metrics.csv")
    bt = pd.concat([bt[bt.method != "ensemble_lgbm_ets"], pd.DataFrame(rows).round(4)], ignore_index=True)
    bt.to_csv(REPORTS_DIR / "backtest_metrics.csv", index=False)
    pd.concat([fc, pd.concat(new)[fc.columns]], ignore_index=True).to_parquet(DATA_DIR / "forecasts.parquet", index=False)
    s = bt.groupby("method")[["wrmsse", "mae", "rmse"]].mean()
    s["fva_vs_seasonal_naive_pct"] = 100 * (1 - s.wrmsse / s.loc["seasonal_naive", "wrmsse"])
    s["fva_vs_auto_ets_pct"] = 100 * (1 - s.wrmsse / s.loc["auto_ets", "wrmsse"])
    s["folds_won_vs_auto_ets"] = [int((bt[bt.method == m].set_index("fold").wrmsse <
                                       bt[bt.method == "auto_ets"].set_index("fold").wrmsse).sum()) for m in s.index]
    s = s.sort_values("wrmsse").round(4)
    s.to_csv(REPORTS_DIR / "forecast_value_add.csv")
    s[["wrmsse", "mae", "rmse"]].to_csv(REPORTS_DIR / "backtest_summary.csv")
    print(s.to_string())


if __name__ == "__main__":
    main()
