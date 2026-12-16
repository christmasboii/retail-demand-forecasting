"""Own-price elasticity of demand from M5 weekly prices and sales.

Model (per department, then per item where the price actually moved):
    log(weekly units + 1) = b * log(price / regular price) + item-store fixed effect + week fixed effect + error
First attempt used log(price) directly ("naive"): it came out positive for FOODS_2 because prices and
sales both drift upward over an item's life. Using the deviation from the item's own rolling regular
price (temporary price changes, mostly promotions) removes that long-run confounding.
Fixed effects are removed by two-way demeaning (within transformation), so b is identified only from
price changes *within* an item-store over time, net of common weekly shocks (seasonality, SNAP, events).
Caveats (stated in the README): prices are not randomised, promotions may coincide with displays,
and log(units+1) understates elasticity for very slow movers.
"""
import json

import numpy as np
import pandas as pd

from src.config import EXPORTS_DIR, LONG_PATH, REPORTS_DIR

MIN_PRICE_CHANGES = 3   # an item-store needs at least this many distinct prices
MIN_WEEKS = 52


def demean_2way(df: pd.DataFrame, cols: list[str], g1: str, g2: str, iters: int = 10) -> pd.DataFrame:
    x = df[cols].copy()
    for _ in range(iters):
        x = x - x.groupby(df[g1]).transform("mean")
        x = x - x.groupby(df[g2]).transform("mean")
    return x


def ols_slope(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    b = float((x * y).sum() / (x * x).sum())
    resid = y - b * x
    se = float(np.sqrt((resid ** 2).sum() / (len(x) - 1) / (x * x).sum()))
    return b, se


def main() -> None:
    d = pd.read_parquet(LONG_PATH, columns=["id", "item_id", "dept_id", "store_id", "wm_yr_wk", "sales", "sell_price"])
    d = d[d.sell_price.notna()]
    w = d.groupby(["id", "item_id", "dept_id", "store_id", "wm_yr_wk"], observed=True).agg(
        units=("sales", "sum"), price=("sell_price", "mean")).reset_index()
    n_prices = w.groupby("id").price.nunique()
    n_weeks = w.groupby("id").size()
    keep = n_prices[(n_prices >= MIN_PRICE_CHANGES) & (n_weeks >= MIN_WEEKS)].index
    w = w[w.id.isin(keep)].copy()
    w = w.sort_values(["id", "wm_yr_wk"])
    # regular price = centred rolling 13-week median; the deviation from it is a temporary price change
    w["reg_price"] = w.groupby("id").price.transform(lambda s: s.rolling(13, center=True, min_periods=5).median())
    w["ly"], w["lp"] = np.log1p(w.units), np.log(w.price)
    w["lp_naive"] = w["lp"]
    w["lp"] = np.log(w.price / w.reg_price)  # identifying variation: short-run deviations only

    dept_rows = []
    for dept, g in w.groupby("dept_id"):
        dm = demean_2way(g, ["ly", "lp", "lp_naive"], "id", "wm_yr_wk")
        b, se = ols_slope(dm.lp.values, dm.ly.values)
        bn, sen = ols_slope(dm.lp_naive.values, dm.ly.values)
        dept_rows.append({"dept_id": dept, "elasticity": b, "std_err": se, "naive_elasticity": bn, "naive_std_err": sen,
                          "series": g.id.nunique(), "weeks": len(g), "weeks_off_regular_price": int((g.lp.abs() > 0.01).sum())})
    dept = pd.DataFrame(dept_rows).round(4)

    # item-level (pooled across the 4 stores), shrunk toward the department estimate
    w["item_week"] = w.item_id.astype(str) + "_" + w.wm_yr_wk.astype(str)
    dmw = demean_2way(w, ["ly", "lp"], "id", "wm_yr_wk")
    w["dy"], w["dp"] = dmw.ly, dmw.lp
    items = []
    for (item, dpt), g in w.groupby(["item_id", "dept_id"], observed=True):
        if (g.dp ** 2).sum() < 1e-3:
            continue
        b, se = ols_slope(g.dp.values, g.dy.values)
        prior = float(dept.loc[dept.dept_id == dpt, "elasticity"].iloc[0])
        tau2 = 1.0  # prior variance of item effects around the dept mean
        shrunk = (b / se ** 2 + prior / tau2) / (1 / se ** 2 + 1 / tau2)
        items.append({"item_id": item, "dept_id": dpt, "elasticity_raw": b, "std_err": se, "elasticity": shrunk,
                      "avg_price": g.price.mean(), "avg_weekly_units": g.units.mean() / g.id.nunique()})
    items = pd.DataFrame(items).round(4)
    dept.to_csv(REPORTS_DIR / "elasticity_by_dept.csv", index=False)
    items.to_csv(EXPORTS_DIR / "elasticity_by_item.csv", index=False)
    summary = {"items_with_price_variation": int(len(items)), "series_used": int(w.id.nunique()),
               "dept": dept.set_index("dept_id")[["elasticity", "std_err"]].to_dict(orient="index"),
               "share_items_elastic_lt_minus1": round(float((items.elasticity < -1).mean()), 4),
               "median_item_elasticity": round(float(items.elasticity.median()), 4)}
    (REPORTS_DIR / "elasticity_summary.json").write_text(json.dumps(summary, indent=2))
    print(dept.to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
