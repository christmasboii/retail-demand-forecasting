"""Demand forecasting dashboard. Run: streamlit run app/streamlit_app.py (after python run_all.py)."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "exports"
st.set_page_config(page_title="M5 Demand Forecasting", layout="wide")


@st.cache_data
def load():
    items = pd.read_csv(EXP / "dim_item_store.csv")
    if (EXP / "fact_daily_forecast.csv").exists():  # local, item level (not published)
        fact = pd.read_csv(EXP / "fact_daily_forecast.csv").merge(items, on="id")
    else:  # public: store x department totals
        fact = pd.read_csv(EXP / "public" / "store_dept_daily_forecast.csv")
    dates = pd.read_csv(EXP / "dim_date.csv", parse_dates=["date"])
    bt = pd.read_csv(EXP / "backtest_metrics.csv")
    inv = pd.read_csv(EXP / "inventory_simulation.csv")
    hist = pd.read_csv(EXP / "fact_store_dept_daily_sales.csv")
    fact = fact.merge(dates, on="date_key")
    hist = hist.merge(dates, left_on="d_num", right_on="date_key")
    return fact, bt, inv, hist


@st.cache_data
def load_upgrades():
    fva = pd.read_csv(EXP / "forecast_value_add.csv")
    q = pd.read_csv(EXP / "fact_quantile_top_items.csv")
    dates = pd.read_csv(EXP / "dim_date.csv", parse_dates=["date"])
    q = q.merge(dates[["date_key", "date"]], on="date_key")
    curve = pd.read_csv(EXP / "service_level_curve.csv")
    elas = pd.read_csv(EXP / "elasticity_by_dept.csv")
    return fva, q, curve, elas


fact, bt, inv, hist = load()
N_SERIES = pd.read_csv(EXP / "dim_item_store.csv").shape[0]
ITEM_LEVEL = "item_id" in fact.columns
fva, qt, curve, elas = load_upgrades()
METHODS = ["seasonal_naive", "moving_avg_28", "lightgbm"]
st.title("Retail demand forecasting: M5, California FOODS")
st.caption(f"{N_SERIES:,} item-store series · last 28-day backtest window shown")

t1, t2, t3, t4, t5, t6 = st.tabs(["Accuracy", "Forecast explorer", "Inventory impact",
                                  "Benchmarks & FVA", "Prediction intervals", "Service level vs cost"])
with t1:
    s = bt.groupby("method")[["wrmsse", "mae", "rmse"]].mean().reindex(METHODS)
    c = st.columns(3)
    for i, m in enumerate(METHODS):
        c[i].metric(m, f"WRMSSE {s.loc[m, 'wrmsse']:.3f}", f"MAE {s.loc[m, 'mae']:.3f}", delta_color="off")
    st.plotly_chart(px.bar(bt, x="window", y="wrmsse", color="method", barmode="group",
                           title="WRMSSE by backtest fold (lower is better)"), width="stretch")
    st.dataframe(bt, width="stretch", hide_index=True)

with t2:
    store = st.selectbox("Store", sorted(fact.store_id.unique()))
    dept = st.selectbox("Department", sorted(fact.dept_id.unique()))
    levels = ["Store x department total", "Single item"] if ITEM_LEVEL else ["Store x department total"]
    level = st.radio("Level", levels, horizontal=True)
    if not ITEM_LEVEL:
        st.caption("Item-level views: see the Prediction intervals tab (top sellers).")
    f = fact[(fact.store_id == store) & (fact.dept_id == dept)]
    if level == "Single item":
        top = f.groupby("item_id")["actual_units"].sum().sort_values(ascending=False).index[:200]
        f = f[f.item_id == st.selectbox("Item (top sellers)", top)]
    g = f.groupby("date")[["actual_units", *METHODS]].sum().reset_index()
    h = hist[(hist.store_id == store) & (hist.dept_id == dept) & (hist.date < g.date.min())].tail(56)
    fig = go.Figure()
    if level != "Single item":
        fig.add_trace(go.Scatter(x=h.date, y=h.sales, name="history", line=dict(color="grey")))
    fig.add_trace(go.Scatter(x=g.date, y=g.actual_units, name="actual", line=dict(color="black", width=3)))
    for m in METHODS:
        fig.add_trace(go.Scatter(x=g.date, y=g[m], name=m, line=dict(dash="dot" if m != "lightgbm" else None)))
    fig.update_layout(height=450, yaxis_title="units")
    st.plotly_chart(fig, width="stretch")

with t3:
    st.write("Same weekly order-up-to policy for every method; safety stock from each method's own past errors.")
    st.dataframe(inv, width="stretch", hide_index=True)
    st.plotly_chart(px.scatter(inv, x="avg_inventory_value", y="stockout_days", text="method", size_max=20,
                               title="Stock-out days vs average inventory value (bottom-left is better)"),
                    width="stretch")

with t4:
    st.write("Forecast value added (FVA): % WRMSSE improvement vs a benchmark, mean of 3 rolling folds. "
             "AutoETS / Croston / TSB / ADIDA fitted per series with statsforecast.")
    st.dataframe(fva, width="stretch", hide_index=True)
    st.plotly_chart(px.bar(fva.sort_values("wrmsse"), x="method", y="wrmsse",
                           title="Mean WRMSSE by method (lower is better)"), width="stretch")

with t5:
    st.write("Quantile LightGBM (P10 / P50 / P90), window d_1914-d_1941. P10-P90 covers 79.7% of actuals "
             "(target 80%). Shown for the top 20 sellers per store x department.")
    c1, c2 = st.columns(2)
    qs = c1.selectbox("Store ", sorted(qt.store_id.unique()))
    qd = c2.selectbox("Department ", sorted(qt.dept_id.unique()))
    sub = qt[(qt.store_id == qs) & (qt.dept_id == qd)]
    it = st.selectbox("Item", sub.groupby("item_id")["actual_units"].sum().sort_values(ascending=False).index)
    g = sub[sub.item_id == it].sort_values("date")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=g.date, y=g.q90, line=dict(width=0), showlegend=False))
    fig.add_trace(go.Scatter(x=g.date, y=g.q10, fill="tonexty", line=dict(width=0), name="P10-P90"))
    fig.add_trace(go.Scatter(x=g.date, y=g.q50, name="P50", line=dict(dash="dot")))
    fig.add_trace(go.Scatter(x=g.date, y=g.actual_units, name="actual", line=dict(color="black", width=3)))
    fig.update_layout(height=420, yaxis_title="units")
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Coverage for this item: {((g.actual_units >= g.q10) & (g.actual_units <= g.q90)).mean():.0%}")

with t6:
    st.write("Each policy is run across safety factors z = 0 to 3. Read across at a target fill rate to compare "
             "the holding cost each forecast needs.")
    target = st.slider("Target fill rate", 0.90, 0.96, 0.95, 0.005)
    st.plotly_chart(px.line(curve, x="fill_rate", y="holding_cost", color="policy", markers=True,
                            title="Holding cost (28 days) vs fill rate").add_vline(x=target, line_dash="dash"),
                    width="stretch")
    rows = []
    for pol, c in curve.groupby("policy"):
        c = c.sort_values("fill_rate")
        ok = c.fill_rate.max() >= target
        cost = float(np.interp(target, c.fill_rate, c.holding_cost)) if ok else None
        rows.append({"policy": pol, "holding_cost_at_target": cost, "reachable": ok})
    st.dataframe(pd.DataFrame(rows).sort_values("holding_cost_at_target"), width="stretch", hide_index=True)
    with st.expander("Why there is no price what-if simulator"):
        st.write("Log-log price elasticity was estimated per department. Even after controlling for "
                 "promotions, the estimates are positive (higher price, higher sales), which is not credible. "
                 "M5 price changes are mostly confounded with promotions and assortment changes, so the data "
                 "cannot identify a causal price effect. I left the simulator out rather than ship wrong numbers.")
        st.dataframe(elas, width="stretch", hide_index=True)
