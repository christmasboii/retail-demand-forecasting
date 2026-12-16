"""WRMSSE (the M5 accuracy metric) restricted to one state + category.

For the CA FOODS subset the M5 hierarchy collapses to 6 distinct levels:
total, store, dept, store x dept, item, item x store. Each level gets equal weight (as in M5);
within a level, series are weighted by their dollar sales over the 28 days before the forecast window.
Scale = mean squared one-step naive error over the series' history from its first non-zero sale.
"""
import numpy as np
import pandas as pd

LEVELS = {
    "total": [],
    "store": ["store_id"],
    "dept": ["dept_id"],
    "store_dept": ["store_id", "dept_id"],
    "item": ["item_id"],
    "item_store": ["item_id", "store_id"],
}


def _agg(wide: pd.DataFrame, keys: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    if not by:
        return wide.sum(axis=0).to_frame().T
    return wide.groupby([keys[c] for c in by], observed=True).sum()


def _scale(hist: np.ndarray) -> np.ndarray:
    out = np.empty(hist.shape[0])
    for i, row in enumerate(hist):
        nz = np.flatnonzero(row)
        r = row[nz[0]:] if len(nz) else row
        d = np.diff(r)
        out[i] = np.mean(d ** 2) if len(d) else np.nan
    return out


def wrmsse(hist: pd.DataFrame, actual: pd.DataFrame, pred: pd.DataFrame, price_28: pd.DataFrame,
           keys: pd.DataFrame) -> tuple[float, dict]:
    """All wide frames are indexed by series id; columns are days.

    hist: sales before the window; actual/pred: the 28-day window; price_28: sell price over the
    last 28 days of hist (for dollar weights); keys: id -> item_id, store_id, dept_id.
    """
    keys = keys.loc[hist.index]
    dollars = (hist.iloc[:, -28:].values * price_28.loc[hist.index].fillna(0).values).sum(axis=1)
    dollars = pd.Series(dollars, index=hist.index)
    per_level = {}
    for name, by in LEVELS.items():
        h = _agg(hist, keys, by)
        a = _agg(actual, keys, by)
        p = _agg(pred, keys, by)
        w = dollars.groupby([keys[c] for c in by]).sum() if by else pd.Series([dollars.sum()])
        w = (w / w.sum()).values
        scale = _scale(h.values)
        mse = np.mean((a.values - p.values) ** 2, axis=1)
        rmsse = np.sqrt(mse / scale)
        ok = np.isfinite(rmsse)
        per_level[name] = float(np.sum(w[ok] * rmsse[ok]))
    return float(np.mean(list(per_level.values()))), per_level
