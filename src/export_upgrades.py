"""Small dashboard-ready exports for the upgrade analyses (quantiles, FVA, service-level curve).

Keeps exports/ small enough for Streamlit Community Cloud: quantile bands only for the
top 20 sellers in each store x department.
"""
import shutil

import pandas as pd

from src.config import DATA_DIR as DATA
from src.config import EXPORTS_DIR as EXP
from src.config import REPORTS_DIR as REP


def main():
    q = pd.read_parquet(DATA / "quantiles.parquet")
    items = pd.read_csv(EXP / "dim_item_store.csv")
    q = q.merge(items[["id", "item_id", "store_id", "dept_id"]], on="id")
    top = (q.groupby(["store_id", "dept_id", "id"])["sales"].sum().reset_index()
           .sort_values("sales", ascending=False).groupby(["store_id", "dept_id"]).head(20))
    out = q[q.id.isin(top.id)].copy()
    for c in ["q10", "q50", "q90"]:
        out[c] = out[c].clip(lower=0).round(3)
    out.rename(columns={"d_num": "date_key", "sales": "actual_units"}).to_csv(
        EXP / "fact_quantile_top_items.csv", index=False)
    for f in ["forecast_value_add.csv", "service_level_curve.csv", "elasticity_by_dept.csv"]:
        shutil.copy(REP / f, EXP / f)
    print(f"quantile rows exported: {len(out):,}")
    # aggregated forecast table for the public dashboard (no item-level daily sales)
    f = pd.read_csv(EXP / "fact_daily_forecast.csv").merge(items[["id", "store_id", "dept_id"]], on="id")
    agg = f.groupby(["store_id", "dept_id", "date_key"])[["actual_units", "lightgbm", "moving_avg_28", "seasonal_naive"]].sum()
    (EXP / "public").mkdir(exist_ok=True)
    agg.round(2).reset_index().to_csv(EXP / "public" / "store_dept_daily_forecast.csv", index=False)


if __name__ == "__main__":
    main()
