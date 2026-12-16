"""Probabilistic forecasts: LightGBM quantile models (P10 / P50 / P90) on the last backtest fold.

Reports pinball loss per quantile and the empirical coverage of the P10-P90 interval (target 80%),
next to the interval you get from the point model + normal residuals. Saves data/quantiles.parquet.
"""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.backtest import DROP, folds
from src.config import DATA_DIR, FEAT_PATH, HORIZON, N_FOLDS, REPORTS_DIR, SEED

QUANTILES = [0.1, 0.5, 0.9]
PARAMS = dict(learning_rate=0.08, num_leaves=127, min_child_samples=200, subsample=0.7, subsample_freq=1,
              colsample_bytree=0.7, n_estimators=500, random_state=SEED, verbose=-1)


def pinball(y, q_pred, q):
    d = y - q_pred
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def main() -> None:
    feat = pd.read_parquet(FEAT_PATH)
    X_cols = [c for c in feat.columns if c not in DROP]
    start = folds()[-1]
    tr = feat[feat.d_num < start]
    te = feat[feat.d_num.between(start, start + HORIZON - 1)]
    out = te[["id", "d_num", "sales"]].copy()
    for q in QUANTILES:
        m = lgb.LGBMRegressor(objective="quantile", alpha=q, **PARAMS).fit(tr[X_cols], tr["sales"])
        out[f"q{int(q * 100)}"] = np.clip(m.predict(te[X_cols]), 0, None)
        print(f"fitted q={q}")
    # enforce non-crossing quantiles
    qs = np.sort(out[["q10", "q50", "q90"]].values, axis=1)
    out[["q10", "q50", "q90"]] = qs
    out.to_parquet(DATA_DIR / "quantiles.parquet", index=False)

    y = out["sales"].values
    res = {f"pinball_q{int(q * 100)}": pinball(y, out[f"q{int(q * 100)}"].values, q) for q in QUANTILES}
    res["coverage_p10_p90_quantile_model"] = float(np.mean((y >= out.q10) & (y <= out.q90)))
    res["avg_interval_width_quantile_model"] = float((out.q90 - out.q10).mean())

    # comparison: point LightGBM + normal residuals (sigma per series from the previous fold)
    fc = pd.read_parquet(DATA_DIR / "forecasts.parquet")
    lg = fc[fc.method == "lightgbm"]
    prev = lg[lg.fold == N_FOLDS - 1].merge(feat[["id", "d_num", "sales"]], on=["id", "d_num"], how="left").fillna({"sales": 0})
    sigma = (prev.sales - prev.forecast).groupby(prev.id).std().rename("sigma")
    last = lg[lg.fold == N_FOLDS].merge(out[["id", "d_num", "sales"]], on=["id", "d_num"]).merge(sigma, on="id")
    lo = np.clip(last.forecast - 1.2816 * last.sigma, 0, None)
    hi = last.forecast + 1.2816 * last.sigma
    res["coverage_p10_p90_point_plus_normal"] = float(np.mean((last.sales >= lo) & (last.sales <= hi)))
    res["avg_interval_width_point_plus_normal"] = float((hi - lo).mean())
    res["pinball_q50_vs_point_lgbm_mae_over_2"] = float(np.mean(np.abs(last.sales - last.forecast)) / 2)
    res["window"] = f"d_{start}-d_{start + HORIZON - 1}"
    (REPORTS_DIR / "quantile_metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
