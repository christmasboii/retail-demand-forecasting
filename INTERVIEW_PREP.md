# Interview prep: retail demand forecasting

**1. Why WRMSSE and not MAPE?**
Most series are intermittent, so MAPE divides by zero or explodes. WRMSSE scales each series' error by its own
naive in-sample error (so series are comparable) and weights by dollar sales (so important items count more).
It is also computed at 6 aggregation levels, so it rewards getting store and department totals right, not only items.

**2. How did you prevent leakage?**
Every demand feature (lags, rolling means) is at least 28 days old relative to the last training day, so the
whole 28-day forecast window uses only information available before it starts. Backtests are rolling-origin
(train up to d, test d+1..d+28), never random splits.

**3. Why one global LightGBM instead of one model per series?**
5,748 series, many sparse. A global model shares patterns (weekly cycle, price effects, events) across items, needs
one training run per fold, and learns from items with little history. Tweedie loss fits zero-heavy counts.

**4. Your model beat seasonal naive by 21%. Is that impressive?**
Seasonal naive is a weak bar. The stronger bar is AutoETS, a tuned statistical model per series: LightGBM beats it by
7.1% and lost one fold to it. The LightGBM + ETS blend beats it by 8.2% and wins all 3 folds. I report FVA against both.

**5. Why do Croston/TSB/ADIDA score badly when they were built for intermittent demand?**
Their MAE is reasonable, but they predict a flat rate. WRMSSE also scores aggregated levels where the weekly pattern
is strong, and a flat forecast misses it. The right method depends on the metric and the decision it supports.

**6. How do you know your prediction intervals are good?**
Coverage: the P10–P90 band contains 79.7% of actual values in the holdout (target 80%). I also report pinball loss
per quantile and average width, and compared against a simple point ± normal band (79.8% coverage, narrower).

**7. How did forecast accuracy turn into money?**
A periodic-review order-up-to simulation on all series: order up to expected demand over lead time + review period
plus z × σ. Sweeping z traces a fill-rate vs holding-cost curve per forecast. At 95% fill, LightGBM needs $5,384 vs
$6,939 for seasonal naive: 22% less, because smaller errors need less safety stock.

**8. Why did the P50-based policy fail?**
For intermittent items the median is often 0, so ordering up to the median plus a band under-stocks systematically;
it maxes out at 94.0% fill. Inventory needs the mean as the base; quantiles are best used to size the buffer.

**9. You dropped the price simulator. Why?**
Estimated elasticities were positive (higher price, more sales), even after removing promotion weeks; only 1.9% of
items came out elastic. That means price is confounded with other changes in history. Shipping a simulator on those
numbers would mislead. I would design price tests (A/B by store or week) to get causal estimates.

**10. What would you do next in production?**
Reconcile forecasts across the hierarchy (MinT) if planners override at department level; retrain weekly; monitor
WRMSSE and fill rate by store × department; account for censored demand during stock-outs (recorded sales
understate true demand); and use real lead times and order costs per supplier.
