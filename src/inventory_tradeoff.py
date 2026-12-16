"""Service level vs inventory cost: point-forecast safety stock vs quantile-based safety stock.

Same weekly order-up-to policy as src/inventory.py, swept over the safety factor z, for three policies:
- seasonal_naive + normal residual sigma (baseline)
- lightgbm point forecast + per-series residual sigma from the previous fold (constant over time)
- lightgbm quantiles: P50 as the base forecast; daily spread from the P10-P90 band
  (sigma_t = (P90 - P10) / 2.563), so safety stock rises exactly on the days the model is unsure about
- lightgbm point (mean) forecast as the base + the time-varying quantile-band spread. The P50 version under-orders:
  for intermittent items the median day is often 0, so a sum of medians is far below expected demand.
For each policy we read off the holding cost at a 95% fill rate (linear interpolation along the curve).
"""
import json

import matplotlib
import numpy as np
import pandas as pd

from src.config import (
    DATA_DIR,
    HOLDING_RATE_ANNUAL,
    HORIZON,
    LEAD_TIME,
    LONG_PATH,
    N_FOLDS,
    REPORTS_DIR,
    REVIEW_PERIOD,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

Z_GRID = np.round(np.arange(0.0, 3.01, 0.25), 2)


def simulate(demand, base, sigma_daily, price, z):
    """base, sigma_daily: (n, T). Safety stock over the cover window = z * sqrt(sum sigma_t^2)."""
    n, T = demand.shape
    cover = LEAD_TIME + REVIEW_PERIOD
    pad = lambda a: np.concatenate([a, np.repeat(a.mean(axis=1, keepdims=True), cover, axis=1)], axis=1)  # noqa: E731
    b, s2 = pad(base), pad(sigma_daily ** 2)
    target = lambda t: b[:, t:t + cover].sum(axis=1) + z * np.sqrt(s2[:, t:t + cover].sum(axis=1))  # noqa: E731
    on_hand = target(0)
    pipeline = np.zeros((n, T + LEAD_TIME + 1))
    sold = holding = 0.0
    stockout_days = 0
    for t in range(T):
        on_hand += pipeline[:, t]
        if t % REVIEW_PERIOD == 0:
            pos = on_hand + pipeline[:, t + 1:].sum(axis=1)
            pipeline[:, t + LEAD_TIME] += np.maximum(0, np.round(target(t) - pos))
        d = demand[:, t]
        s = np.minimum(on_hand, d)
        stockout_days += int((d > on_hand).sum())
        sold += s.sum()
        on_hand -= s
        holding += (on_hand * price).sum() * HOLDING_RATE_ANNUAL / 365
    return {"fill_rate": sold / demand.sum(), "holding_cost": holding, "stockout_days": stockout_days}


def at_fill(curve: pd.DataFrame, target: float = 0.95) -> dict:
    c = curve.sort_values("fill_rate")
    if c.fill_rate.max() < target:
        return {"holding_cost": None, "z": None}
    hc = float(np.interp(target, c.fill_rate, c.holding_cost))
    return {"holding_cost": hc, "z": float(np.interp(target, c.fill_rate, c.z))}


def main() -> None:
    fc = pd.read_parquet(DATA_DIR / "forecasts.parquet")
    q = pd.read_parquet(DATA_DIR / "quantiles.parquet")
    long = pd.read_parquet(LONG_PATH, columns=["id", "d_num", "sales", "sell_price"])
    act = long.pivot(index="id", columns="d_num", values="sales")
    days = sorted(q.d_num.unique())
    price = long[long.d_num.isin(days)].groupby("id").sell_price.mean()
    ids = price.dropna().index.intersection(q.id.unique())
    demand = act.loc[ids, days].values.astype(float)
    p = price.loc[ids].values

    def point_policy(method):
        last = fc[(fc.method == method) & (fc.fold == N_FOLDS)].pivot(index="id", columns="d_num", values="forecast")
        prev = fc[(fc.method == method) & (fc.fold == N_FOLDS - 1)].pivot(index="id", columns="d_num", values="forecast")
        sig = (act.loc[ids, prev.columns].values - prev.loc[ids].values).std(axis=1)
        return last.loc[ids, days].values, np.repeat(sig[:, None], HORIZON, axis=1)

    qq = {c: q.pivot(index="id", columns="d_num", values=c).reindex(index=ids, columns=days).fillna(0).values
          for c in ["q10", "q50", "q90"]}
    policies = {"seasonal_naive (point + residual sigma)": point_policy("seasonal_naive"),
                "lightgbm (point + residual sigma)": point_policy("lightgbm"),
                "lightgbm quantiles (P50 + P10-P90 band)": (qq["q50"], (qq["q90"] - qq["q10"]) / 2.563),
                "lightgbm point + quantile-band sigma": (point_policy("lightgbm")[0], (qq["q90"] - qq["q10"]) / 2.563)}
    rows = []
    for name, (base, sig) in policies.items():
        for z in Z_GRID:
            rows.append({"policy": name, "z": z, **simulate(demand, base, sig, p, z)})
    curve = pd.DataFrame(rows)
    curve.round(5).to_csv(REPORTS_DIR / "service_level_curve.csv", index=False)
    summary = {name: at_fill(curve[curve.policy == name]) for name in policies}
    summary["target_fill_rate"] = 0.95
    summary["max_fill_rate"] = curve.groupby("policy").fill_rate.max().round(4).to_dict()
    (REPORTS_DIR / "service_level_summary.json").write_text(json.dumps(summary, indent=2))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, g in curve.groupby("policy"):
        ax.plot(g.holding_cost, 100 * g.fill_rate, marker="o", ms=3, label=name)
    ax.axhline(95, ls=":", c="grey")
    ax.set_xlabel("holding cost over 28 days ($)")
    ax.set_ylabel("fill rate (%)")
    ax.set_title("Service level vs inventory cost (CA FOODS, last 28 days)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "service_level_curve.png", dpi=150)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
