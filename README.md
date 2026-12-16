# Retail Demand Forecasting & Inventory Impact: M5 (Walmart, California FOODS)

> **Business impact (measured on the last 28 days of data, 5,748 item-store series):**
> at the same **95% fill rate**, stock policies driven by my LightGBM forecast need **$5,384 of holding cost vs
> $6,939** for a seasonal-naive forecast: **22% less inventory cost for the same service level**. The forecast is
> **8.2% more accurate than a tuned AutoETS** statistical benchmark (LightGBM + ETS blend, all 3 backtest folds won)
> and gives **P10–P90 intervals that cover 79.7% of actual sales** (target 80%).

This project forecasts daily unit demand for **5,748 item-store series** (California, 4 stores, FOODS category,
19.5M units sold from 2011 to 2016) for the next 28 days. It then checks whether a better forecast actually changes
inventory decisions: stock-outs, stock held and holding cost.

**Stack:** DuckDB (SQL reshaping) · pandas/numpy · LightGBM (Tweedie + quantile) · statsforecast (AutoETS, Croston, TSB, ADIDA) ·
WRMSSE from scratch · Streamlit + Plotly · Power BI-ready star schema

| Benchmarks & forecast value added | Prediction intervals | Service level vs cost |
|---|---|---|
| ![](docs/screenshots/02_benchmarks___fva.png) | ![](docs/screenshots/03_prediction_intervals.png) | ![](docs/screenshots/04_service_level_vs_cost.png) |

## Architecture
```mermaid
flowchart LR
    A[M5 CSVs<br/>sales, calendar, prices] -->|DuckDB UNPIVOT + joins| B[(11.2M long rows<br/>parquet)]
    B --> C[Lag >= 28 features<br/>numpy grid 5,748 x 1,941]
    C --> D[Global LightGBM<br/>Tweedie]
    C --> Q[Quantile LightGBM<br/>P10 / P50 / P90]
    B --> S[statsforecast<br/>AutoETS, Croston, TSB, ADIDA]
    D --> E[LightGBM + ETS blend]
    S --> E
    D --> W[3-fold rolling backtest<br/>WRMSSE, MAE, FVA]
    E --> W
    S --> W
    D --> I[Inventory simulation<br/>order-up-to, z grid 0-3]
    Q --> I
    I --> K[Service level vs holding cost]
    W --> X[Star schema CSVs]
    K --> X
    X --> Y[Streamlit / Power BI]
```

## Results (all numbers measured, from `reports/`)

### 1. Forecast accuracy: 3 rolling-origin backtests, 28 days each (d_1858–d_1941)
| Method | WRMSSE ↓ | MAE (units/day) ↓ | FVA vs seasonal naive | FVA vs AutoETS | Folds won vs AutoETS |
|---|---|---|---|---|---|
| Croston (optimised) | 1.104 | 1.511 | −31.0% | −53.3% | 0/3 |
| ADIDA | 1.071 | 1.430 | −27.1% | −48.7% | 0/3 |
| Moving average (28 days) | 1.063 | 1.416 | −26.1% | −47.5% | 0/3 |
| TSB | 1.058 | 1.413 | −25.5% | −46.9% | 0/3 |
| Seasonal naive (repeat last week) | 0.843 | 1.683 | 0 | −17.0% | 0/3 |
| AutoETS (per series) | 0.720 | 1.403 | +14.5% | 0 | n/a |
| Global LightGBM (Tweedie) | 0.669 | 1.367 | +20.6% | +7.1% | 2/3 |
| **LightGBM + AutoETS blend (50/50)** | **0.661** | **1.357** | **+21.6%** | **+8.2%** | **3/3** |

FVA (forecast value added) = % reduction in WRMSSE vs the benchmark. Per-fold WRMSSE: blend 0.720 / 0.608 / 0.655,
AutoETS 0.758 / 0.736 / 0.667, LightGBM 0.740 / 0.564 / 0.703. LightGBM alone **loses to AutoETS in fold 3**;
the blend wins every fold.

The intermittent-demand methods (Croston, TSB, ADIDA) have reasonable MAE but poor WRMSSE. They forecast a flat
rate, so they miss the weekly pattern that WRMSSE's dollar-weighted upper levels (store, department) reward.

### 2. Uncertainty: quantile LightGBM, window d_1914–d_1941
| | P10–P90 coverage (target 80%) | Average interval width (units) |
|---|---|---|
| **Quantile LightGBM (P10 / P90 models)** | **79.7%** | 4.13 |
| Point forecast ± normal residual band | 79.8% | 3.61 |

Pinball loss: P10 0.201, P50 0.683, P90 0.430. Both interval methods are well calibrated at the 80% level;
the quantile band is wider on average but asymmetric, which matters for intermittent items.

### 3. Inventory: service level vs holding cost, last 28 days, all 5,748 series
Weekly review, 3-day lead time, order up to forecast demand over lead time + review period, plus z × σ safety stock.
Each policy is run for z = 0 to 3, and the cost of reaching a target fill rate is read off the curve.

| Forecast / safety-stock method | Holding cost at 95% fill ↓ | z needed | Max fill reached |
|---|---|---|---|
| Seasonal naive point + residual σ | $6,939 | 2.19 | 96.0% |
| LightGBM point + residual σ | $5,430 | 2.01 | 96.5% |
| **LightGBM point + σ from quantile band** | **$5,384** | **1.98** | **96.7%** |
| LightGBM P50 + quantile band | cannot reach 95% | n/a | 94.0% |

**LightGBM cuts the holding cost of a 95% fill rate by 22.4%** vs seasonal naive. With the fixed z = 1.645 policy
(`reports/inventory_simulation.csv`) it also gives 10.5% fewer stock-out days and 16.3% less average inventory
value at the same time.

**Assumptions:** lost sales (no backorders). Holding cost is 25% of item price per year. Prices are the M5 sell prices (USD).
Demand is the recorded M5 sales, so demand during real stock-outs is under-recorded.

## Problems found and fixed (and what did not work)
- **LightGBM was not best in every fold.** Adding AutoETS as a proper statistical benchmark showed LightGBM losing fold 3.
  A 50/50 blend with AutoETS wins all 3 folds. Without that benchmark I would have over-claimed.
- **Median-based safety stock fails on intermittent demand.** Ordering up to P50 + band tops out at 94.0% fill,
  because the median of an intermittent series is often 0. Using the mean (point) forecast as the base and the
  quantile band only to size σ fixed it, and it is the cheapest policy at 95%.
- **Price elasticity could not be identified (negative result, not shipped).**
  Log-log demand on price per department gave elasticities of −0.14 / +0.25 / −0.03 (naive) and
  +0.41 / +0.33 / +1.69 after controlling for promotion weeks. A positive elasticity (raise price, sell more) is not
  credible, and only 1.9% of items came out elastic (< −1). Price changes in M5 are confounded with other changes
  (trend, assortment, promotions), so I **chose not to build a price what-if simulator** on numbers I would not defend.
  Details in `reports/elasticity_by_dept.csv`.
- **Hierarchy:** forecasts are made at item × store and summed upward, so they are coherent by construction.
  WRMSSE is computed over 6 aggregation levels (total, store, department, store × department, item, item × store),
  so accuracy at each level is already part of the score. I did not add MinT reconciliation.

## How it works
1. **SQL reshaping** (`sql/long_sales.sql`): DuckDB `UNPIVOT`s the 1,941 day columns into 11.2M long rows, then joins the
   calendar (events, SNAP days) and weekly sell prices.
2. **Features** (`src/features.py`): lags 28–56, rolling means and std, same-weekday averages, product age, relative price,
   week-on-week price change, calendar and event flags. Every demand feature is lagged ≥ 28 days, so one model forecasts
   all 28 days of a window with no recursion and no leakage. Computed on a 2-D numpy grid in about 35 seconds.
3. **Backtest** (`src/backtest.py`, `src/stat_baselines.py`, `src/ensemble.py`): 3 rolling origins; naive, moving average,
   AutoETS / Croston / TSB / ADIDA per series (statsforecast), a global LightGBM retrained per fold, and the blend.
4. **WRMSSE** (`src/wrmsse.py`): the M5 metric from scratch, restricted to the CA-FOODS hierarchy, dollar-weighted.
5. **Quantiles** (`src/quantile.py`): separate LightGBM quantile models for α = 0.1, 0.5, 0.9; pinball loss and coverage.
6. **Inventory** (`src/inventory.py`, `src/inventory_tradeoff.py`): vectorised simulation over all series and a z grid.
7. **Exports and dashboard**: star schema in `exports/` for Power BI (item-level files local only); Streamlit app with 6 tabs
   (accuracy, forecast explorer, inventory, benchmarks & FVA, prediction intervals, service level vs cost).

## Run it
```bash
pip install -r requirements.txt
kaggle competitions download -c m5-forecasting-accuracy -p data   # accept the competition rules first; unzip into data/
python run_all.py                       # ~15 min on a laptop
python -m src.stat_baselines && python -m src.ensemble && python -m src.quantile
python -m src.inventory_tradeoff && python -m src.export_upgrades
streamlit run app/streamlit_app.py
pytest -q
```
The dashboard reads only aggregated files in `exports/` (store × department totals, a 240-series sample for the
interval view, and result tables), so it runs on Streamlit Community Cloud without the raw data.

**Data:** [M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy) (Kaggle competition data;
download it yourself after accepting the rules). Item-level daily exports for Power BI (`fact_daily_forecast`,
`fact_inventory_by_series`) are generated locally and not committed.

## CV bullets
- Forecast daily demand for 5,748 Walmart item-store series (M5, 19.5M units) with DuckDB and LightGBM; a LightGBM + AutoETS blend cut WRMSSE 8.2% vs a tuned AutoETS benchmark and 21.6% vs seasonal naive, winning all 3 rolling backtests.
- Built quantile forecasts (P10/P50/P90) with 79.7% interval coverage against an 80% target and used them to size safety stock in a vectorised inventory simulation across all series.
- Showed the forecast needs 22% less holding cost ($5.4K vs $6.9K per 28 days) to reach a 95% fill rate; documented why price elasticity could not be identified from the data instead of shipping a misleading what-if tool.

See also [CASE_STUDY.md](CASE_STUDY.md) and [INTERVIEW_PREP.md](INTERVIEW_PREP.md).
