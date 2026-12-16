# Case study: does a better forecast pay for itself?

**Situation.** A grocery chain (Walmart M5 data, California, FOODS: 4 stores, 5,748 item-store series) sets weekly
orders from a forecast. Most series are intermittent: many days sell zero. Too little stock loses sales;
too much ties up cash and costs about 25% of item value per year to hold.

**Question.** Is a machine-learning forecast worth it, measured in inventory money, not only in forecast error?

**Approach.**
1. Reshaped 1,941 daily columns into 11.2M rows in DuckDB and built leakage-safe features (every demand
   feature at least 28 days old, so one model covers the whole 28-day horizon).
2. Compared 8 methods over 3 rolling 28-day backtests with the M5 WRMSSE metric, including a tuned AutoETS and
   three intermittent-demand methods (Croston, TSB, ADIDA), not just naive baselines.
3. Added P10/P50/P90 quantile forecasts and checked that the 80% interval really covers 80%.
4. Simulated a weekly order-up-to policy for every series at 13 safety-stock levels and read off the cost of
   reaching each fill rate.

**Findings.**
| | Result |
|---|---|
| Accuracy | LightGBM + AutoETS blend: WRMSSE 0.661, **8.2% better than AutoETS**, 21.6% better than seasonal naive, all 3 folds won |
| Uncertainty | P10–P90 interval covers **79.7%** of actual sales (target 80%) |
| Money | 95% fill rate costs **$5,384** in holding with LightGBM vs **$6,939** with seasonal naive: **−22%** |

**What did not work, and why that matters.**
- LightGBM alone lost one fold to AutoETS. A simple blend fixed it; a stronger benchmark kept the claim honest.
- Ordering up to the *median* forecast cannot reach 95% fill on intermittent items (max 94.0%), because the median
  is often 0. The mean forecast plus a quantile-sized buffer works.
- Price elasticity came out positive even after controlling for promotions, so price effects cannot be identified
  from this data. I did not ship a pricing simulator.

**Recommendation.** Use the blended forecast for replenishment and size safety stock from the quantile band.
Track fill rate and holding cost per store × department monthly; re-check the blend weight each quarter.
To estimate price effects, run controlled price tests instead of mining history.
