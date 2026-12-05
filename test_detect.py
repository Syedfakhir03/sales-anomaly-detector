"""Run: python test_detect.py"""
import numpy as np
import pandas as pd
import importlib.util
from detect import evaluate, load, rolling_zscore, run_all

df, _, _ = load("Synthetic store (labelled problems)")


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


def test_uci_aggregation_drops_cancellations_and_returns():
    spec = importlib.util.spec_from_file_location("fetch", "data/fetch_uci_online_retail.py")
    fetch = importlib.util.module_from_spec(spec); spec.loader.exec_module(fetch)
    tx = pd.DataFrame({
        "Invoice": ["1", "1", "C2", "3", "4"],
        "Quantity": [2, 1, 5, -1, 3],
        "Price": [10.0, 5.0, 10.0, 10.0, 1.0],
        "InvoiceDate": pd.to_datetime(["2010-01-04 09:00", "2010-01-04 15:00", "2010-01-04 10:00", "2010-01-05 10:00", "2010-01-05 11:00"]),
    })
    daily = fetch.daily_revenue(tx)
    assert daily["revenue"].tolist() == [25.0, 3.0] and len(daily) == 2


def test_runs_without_labels():
    results, flags = run_all(df.drop(columns=["anomaly", "event"]), period=6)
    assert results is None and len(flags) == 3


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("passed", name)
