"""Run: python test_detect.py"""
import numpy as np
import pandas as pd
from detect import evaluate, rolling_zscore, run_all

df = pd.read_csv("data/daily_sales.csv", parse_dates=["date"])


def test_zscore_catches_obvious_drop():
    s = pd.Series(np.r_[np.full(40, 100.0) + np.random.default_rng(0).normal(0, 2, 40), 30.0])
    assert rolling_zscore(s).iloc[-1]


def test_promo_days_are_never_alerts():
    flags = np.ones(len(df), dtype=bool)  # flag everything
    _, kept = evaluate(flags, df)
    assert not kept[df["event"].eq("promo").to_numpy()].any()


def test_arima_is_best_and_reasonable():
    results, _ = run_all(df)
    best = max(results, key=lambda k: results[k]["f1"])
    assert best == "Seasonal ARIMA interval" and results[best]["recall"] >= 0.75


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("passed", name)
