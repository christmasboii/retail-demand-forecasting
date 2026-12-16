"""Rolling-origin backtest over the last N_FOLDS 28-day windows.

Methods: seasonal naive (repeat last week), 28-day moving average, global LightGBM (Tweedie).
Outputs: data/forecasts.parquet (every method x fold x series x day) and reports/backtest_metrics.*
"""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import DATA_DIR, FEAT_PATH, HORIZON, LAST_DAY, LONG_PATH, MODELS_DIR, N_FOLDS, REPORTS_DIR, SEED
from src.wrmsse import wrmsse

TARGET = "sales"
DROP = {"id", "date", "d_num", "wm_yr_wk", "sales", "year", "event_name_2"}
PARAMS = dict(objective="tweedie", tweedie_variance_power=1.1, learning_rate=0.05, num_leaves=127,
              min_child_samples=100, subsample=0.7, subsample_freq=1, colsample_bytree=0.7,
              reg_lambda=1.0, n_estimators=1200, random_state=SEED, verbose=-1)


def folds():
    return [(LAST_DAY - HORIZON * (N_FOLDS - i) + 1) for i in range(N_FOLDS)]  # window start days


def baselines(wide: pd.DataFrame, start: int) -> dict[str, pd.DataFrame]:
    hist = wide.loc[:, wide.columns < start]
    days = list(range(start, start + HORIZON))
    last7 = hist.iloc[:, -7:].values
    snaive = np.tile(last7, (1, HORIZON // 7))
    ma = np.repeat(hist.iloc[:, -28:].mean(axis=1).values[:, None], HORIZON, axis=1)
    return {"seasonal_naive": pd.DataFrame(snaive, index=wide.index, columns=days),
            "moving_avg_28": pd.DataFrame(ma, index=wide.index, columns=days)}


def main() -> None:
    long = pd.read_parquet(LONG_PATH, columns=["id", "item_id", "store_id", "dept_id", "d_num", "sales", "sell_price"])
    wide = long.pivot(index="id", columns="d_num", values="sales").astype(float)
    price = long.pivot(index="id", columns="d_num", values="sell_price")
    keys = long.drop_duplicates("id").set_index("id")[["item_id", "store_id", "dept_id"]]
    del long

    feat = pd.read_parquet(FEAT_PATH)
    X_cols = [c for c in feat.columns if c not in DROP]
    rows, all_fc, imp = [], [], None
    for k, start in enumerate(folds()):
        days = list(range(start, start + HORIZON))
        tr = feat[feat.d_num < start]
        te = feat[feat.d_num.between(start, start + HORIZON - 1)]
        model = lgb.LGBMRegressor(**PARAMS).fit(tr[X_cols], tr[TARGET])
        p = te[["id", "d_num"]].assign(pred=np.clip(model.predict(te[X_cols]), 0, None))
        lgb_wide = p.pivot(index="id", columns="d_num", values="pred").reindex(index=wide.index, columns=days).fillna(0)
        if k == N_FOLDS - 1:
            model.booster_.save_model(str(MODELS_DIR / "lgbm_last_fold.txt"))
            imp = pd.Series(model.booster_.feature_importance("gain"), index=X_cols).sort_values(ascending=False)

        methods = {**baselines(wide, start), "lightgbm": lgb_wide}
        hist = wide.loc[:, wide.columns < start]
        actual = wide.loc[:, days]
        price28 = price.loc[:, [d for d in range(start - 28, start)]].ffill(axis=1).bfill(axis=1)
        for name, fc in methods.items():
            score, lvl = wrmsse(hist, actual, fc, price28, keys)
            err = (actual.values - fc.values)
            rows.append({"fold": k + 1, "window": f"d_{start}-d_{start + HORIZON - 1}", "method": name,
                         "wrmsse": score, "mae": np.abs(err).mean(), "rmse": np.sqrt((err ** 2).mean()),
                         "bias": -err.mean(), **{f"lvl_{a}": b for a, b in lvl.items()}})
            all_fc.append(fc.stack().rename("forecast").reset_index().rename(columns={"level_1": "d_num"})
                          .assign(method=name, fold=k + 1))
            print(f"fold {k + 1} {name:<15} WRMSSE {score:.4f}  MAE {np.abs(err).mean():.4f}")

    res = pd.DataFrame(rows)
    res.round(4).to_csv(REPORTS_DIR / "backtest_metrics.csv", index=False)
    summary = res.groupby("method")[["wrmsse", "mae", "rmse", "bias"]].mean().round(4)
    summary.to_csv(REPORTS_DIR / "backtest_summary.csv")
    (REPORTS_DIR / "backtest_summary.json").write_text(json.dumps(summary.to_dict(orient="index"), indent=2))
    imp.head(25).rename("gain").to_csv(REPORTS_DIR / "feature_importance.csv", index_label="feature")
    fc = pd.concat(all_fc, ignore_index=True)
    fc.columns = ["id", "d_num", "forecast", "method", "fold"]
    fc.to_parquet(DATA_DIR / "forecasts.parquet", index=False)
    print(summary)


if __name__ == "__main__":
    main()
