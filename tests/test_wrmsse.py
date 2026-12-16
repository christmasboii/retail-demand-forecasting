import numpy as np
import pandas as pd

from src.inventory import simulate
from src.wrmsse import wrmsse


def _setup():
    ids = ["a", "b"]
    keys = pd.DataFrame({"item_id": ["i1", "i2"], "store_id": ["s1", "s1"], "dept_id": ["d", "d"]}, index=ids)
    rng = np.random.default_rng(0)
    hist = pd.DataFrame(rng.poisson(3, (2, 100)).astype(float), index=ids)
    act = pd.DataFrame(rng.poisson(3, (2, 28)).astype(float), index=ids)
    price = pd.DataFrame(np.ones((2, 28)), index=ids)
    return hist, act, price, keys


def test_perfect_forecast_scores_zero():
    hist, act, price, keys = _setup()
    s, _ = wrmsse(hist, act, act.copy(), price, keys)
    assert s == 0


def test_worse_forecast_scores_higher():
    hist, act, price, keys = _setup()
    good, _ = wrmsse(hist, act, act + 0.5, price, keys)
    bad, _ = wrmsse(hist, act, act + 3.0, price, keys)
    assert 0 < good < bad


def test_inventory_perfect_forecast_no_stockouts():
    d = np.full((3, 28), 5.0)
    r = simulate(d, d.copy(), np.zeros(3), np.ones(3))
    assert r["stockout_days"].sum() == 0
    assert np.allclose(r["sold_units"], 140)
