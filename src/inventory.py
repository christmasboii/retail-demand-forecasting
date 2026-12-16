"""Inventory simulation: does a better forecast mean fewer stock-outs for the same or less stock?

Policy (same for every forecast method): periodic review every REVIEW_PERIOD days, order-up-to level
    S_t = forecast demand over the next (LEAD_TIME + REVIEW_PERIOD) days + z * sigma * sqrt(L + R)
where sigma is the method's own daily forecast-error std per series, measured on the *previous*
backtest fold (so nothing from the simulated window leaks in). Orders arrive after LEAD_TIME days.
Unmet demand is lost. Demand = actual M5 unit sales in the last 28-day window.
Holding cost = HOLDING_RATE_ANNUAL x sell price / 365 per unit per day on end-of-day stock.
"""
import json

import numpy as np
import pandas as pd

from src.config import (
    DATA_DIR,
    EXPORTS_DIR,
    HOLDING_RATE_ANNUAL,
    HORIZON,
    LEAD_TIME,
    LONG_PATH,
    N_FOLDS,
    REPORTS_DIR,
    REVIEW_PERIOD,
    SERVICE_Z,
)


def simulate(demand: np.ndarray, fc: np.ndarray, sigma: np.ndarray, price: np.ndarray) -> dict:
    """Vectorised over series. demand/fc: (n, T). Returns per-series arrays."""
    n, T = demand.shape
    cover = LEAD_TIME + REVIEW_PERIOD
    # forecast beyond the window end: repeat the mean daily forecast of the window
    fc_ext = np.concatenate([fc, np.repeat(fc.mean(axis=1, keepdims=True), cover, axis=1)], axis=1)
    ss = SERVICE_Z * sigma * np.sqrt(cover)
    on_hand = fc_ext[:, :cover].sum(axis=1) + ss  # start the window at the order-up-to level
    pipeline = np.zeros((n, T + LEAD_TIME + 1))
    stockout_days = np.zeros(n)
    lost = np.zeros(n)
    sold = np.zeros(n)
    holding = np.zeros(n)
    inv_units = np.zeros(n)
    for t in range(T):
        on_hand += pipeline[:, t]
        if t % REVIEW_PERIOD == 0:
            position = on_hand + pipeline[:, t + 1:].sum(axis=1)
            target = fc_ext[:, t:t + cover].sum(axis=1) + ss
            pipeline[:, t + LEAD_TIME] += np.maximum(0, np.round(target - position))
        d = demand[:, t]
        s = np.minimum(on_hand, d)
        stockout_days += d > on_hand
        lost += d - s
        sold += s
        on_hand -= s
        inv_units += on_hand
        holding += on_hand * price * HOLDING_RATE_ANNUAL / 365
    return {"stockout_days": stockout_days, "lost_units": lost, "sold_units": sold,
            "holding_cost": holding, "avg_inventory_units": inv_units / T,
            "avg_inventory_value": inv_units / T * price}


def main() -> None:
    fc = pd.read_parquet(DATA_DIR / "forecasts.parquet")
    long = pd.read_parquet(LONG_PATH, columns=["id", "d_num", "sales", "sell_price"])
    last, prev = N_FOLDS, N_FOLDS - 1
    days = sorted(fc.loc[fc.fold == last, "d_num"].unique())
    act = long.pivot(index="id", columns="d_num", values="sales")
    price = long[long.d_num.isin(days)].groupby("id")["sell_price"].mean()

    rows, per_series = [], []
    for m in fc.method.unique():
        f_last = fc[(fc.method == m) & (fc.fold == last)].pivot(index="id", columns="d_num", values="forecast")
        f_prev = fc[(fc.method == m) & (fc.fold == prev)].pivot(index="id", columns="d_num", values="forecast")
        ids = f_last.index
        resid = act.loc[ids, f_prev.columns].values - f_prev.loc[ids].values
        sigma = resid.std(axis=1)
        # only series actually on sale in the window
        p = price.reindex(ids).values
        on_sale = ~np.isnan(p)
        r = simulate(act.loc[ids, days].values[on_sale], f_last.loc[ids, days].values[on_sale],
                     sigma[on_sale], p[on_sale])
        demand_total = act.loc[ids, days].values[on_sale].sum()
        rows.append({
            "method": m, "series": int(on_sale.sum()),
            "stockout_days": int(r["stockout_days"].sum()),
            "stockout_day_rate": r["stockout_days"].sum() / (on_sale.sum() * HORIZON),
            "fill_rate": r["sold_units"].sum() / demand_total,
            "lost_units": int(r["lost_units"].sum()),
            "avg_inventory_units": r["avg_inventory_units"].sum(),
            "avg_inventory_value": r["avg_inventory_value"].sum(),
            "holding_cost_28d": r["holding_cost"].sum(),
        })
        per_series.append(pd.DataFrame({"id": ids[on_sale], "method": m,
                                        **{k: v for k, v in r.items()}}))
    res = pd.DataFrame(rows).set_index("method")
    res.round(4).to_csv(REPORTS_DIR / "inventory_simulation.csv")
    pd.concat(per_series).round(3).to_csv(EXPORTS_DIR / "fact_inventory_by_series.csv", index=False)
    assumptions = {"lead_time_days": LEAD_TIME, "review_period_days": REVIEW_PERIOD, "service_z": SERVICE_Z,
                   "holding_rate_annual": HOLDING_RATE_ANNUAL, "window": f"d_{days[0]}-d_{days[-1]}",
                   "sigma_from_fold": prev}
    (REPORTS_DIR / "inventory_assumptions.json").write_text(json.dumps(assumptions, indent=2))
    print(res.round(4).to_string())


if __name__ == "__main__":
    main()
