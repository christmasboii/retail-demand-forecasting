"""Lag, rolling, price and calendar features.

Every demand feature is lagged by at least HORIZON (28) days, so one model can forecast all 28 days
of a window using only data available before the window starts (no recursive feedback, no leakage).
The data is a full grid (every series x every day), so lags are computed on a 2-D numpy array.
"""
import numpy as np
import pandas as pd

from src.config import FEAT_PATH, HORIZON, LONG_PATH, TRAIN_START

LAGS = [28, 35, 42, 49, 56]
WINDOWS = [7, 14, 28, 56]


def shift2d(a: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(a, np.nan)
    out[:, k:] = a[:, :-k]
    return out


def rolling_mean2d(a: np.ndarray, w: int) -> np.ndarray:
    c = np.nancumsum(np.nan_to_num(a), axis=1)
    out = np.full_like(a, np.nan)
    out[:, w - 1:] = c[:, w - 1:] - np.concatenate([np.zeros((a.shape[0], 1)), c[:, :-w]], axis=1)
    return out / w


def rolling_std2d(a: np.ndarray, w: int) -> np.ndarray:
    m = rolling_mean2d(a, w)
    m2 = rolling_mean2d(a ** 2, w)
    return np.sqrt(np.clip(m2 - m ** 2, 0, None))


def build(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["id", "d_num"]).reset_index(drop=True)
    ids = df["id"].unique()
    n_days = df["d_num"].nunique()
    assert len(df) == len(ids) * n_days, "expected a full series x day grid"
    y = df["sales"].to_numpy(np.float32).reshape(len(ids), n_days)

    feats = {}
    for k in LAGS:
        feats[f"lag_{k}"] = shift2d(y, k)
    base = shift2d(y, HORIZON)
    for w in WINDOWS:
        feats[f"rmean_{w}"] = rolling_mean2d(base, w)
    feats["rstd_28"] = rolling_std2d(base, 28)
    feats["rmean_7_over_28"] = feats["rmean_7"] / (feats["rmean_28"] + 1e-3)
    # same-weekday mean of the 4 most recent eligible weeks
    feats["dow_mean_4w"] = np.nanmean(np.stack([shift2d(y, k) for k in (28, 35, 42, 49)]), axis=0)
    # days since first sale -> product age; zero-sales streak before the window
    started = np.cumsum(y > 0, axis=1) > 0
    age = np.cumsum(started, axis=1).astype(np.float32)
    feats["age_days"] = shift2d(age, HORIZON) + HORIZON
    for k, v in feats.items():
        df[k] = v.reshape(-1).astype(np.float32)

    # price features
    g = df.groupby("id")["sell_price"]
    df["price_rel_item_mean"] = df["sell_price"] / g.transform("mean")
    df["price_change_wk"] = df["sell_price"] / df.groupby("id")["sell_price"].shift(7) - 1
    df["price_rel_dept_store"] = df["sell_price"] / df.groupby(["store_id", "dept_id", "d_num"])["sell_price"].transform("mean")

    # calendar
    df["dom"] = df["date"].dt.day.astype(np.int8)
    df["woy"] = df["date"].dt.isocalendar().week.astype(np.int8)
    df["is_event"] = df["event_name_1"].notna().astype(np.int8)
    for c in ["item_id", "dept_id", "store_id", "event_name_1", "event_type_1"]:
        df[c] = df[c].astype("category")

    # drop rows before the item was on sale (no price) and the early history used only for lags
    df = df[(df["d_num"] >= TRAIN_START) & df["sell_price"].notna()]
    return df.drop(columns=["event_name_2"])


def main() -> None:
    df = pd.read_parquet(LONG_PATH)
    df["date"] = pd.to_datetime(df["date"])
    out = build(df)
    out.to_parquet(FEAT_PATH, index=False)
    print(f"features: {len(out):,} rows x {out.shape[1]} cols")


if __name__ == "__main__":
    main()
