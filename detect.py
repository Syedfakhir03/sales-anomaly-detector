"""Three ways to flag unusual sales days, from simplest to smartest, plus a scorecard.
Run: python detect.py"""
import json
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from statsmodels.tsa.statespace.sarimax import SARIMAX

# Days the business KNOWS will be unusual. A spike here is expected, not an alert.
KNOWN_EVENTS = {"2024-11-11", "2024-12-12", "2025-11-11", "2025-12-12"}


def rolling_zscore(s, window=28, z=3.0):
    """Method 1: compare each day with the previous 4 weeks. Flag if > 3 standard deviations away.
    Uses the median and MAD (median absolute deviation) so past anomalies don't distort the baseline."""
    past = s.shift(1).rolling(window, min_periods=14)
    median = past.median()
    mad = past.apply(lambda x: np.median(np.abs(x - np.median(x))), raw=True) * 1.4826  # 1.4826 makes MAD comparable to std
    return ((s - median).abs() / mad) > z


def sarima_interval(s, alpha=0.01):
    """Method 2: a seasonal ARIMA model forecasts each day from the days before it (weekly pattern included).
    Flag the day if the actual value falls outside the 99% prediction interval."""
    log_s = np.log(s.to_numpy())  # log: a 50% drop counts the same on a big day as on a small day
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = SARIMAX(log_s, order=(1, 1, 1), seasonal_order=(1, 0, 1, 7)).fit(disp=False)
    lower, upper = fit.get_prediction().conf_int(alpha=alpha).T
    flags = (log_s < lower) | (log_s > upper)
    flags[:14] = False  # the model needs a couple of weeks to warm up
    return pd.Series(flags, index=s.index)


def isolation_forest(s, contamination=0.015):
    """Method 3: an ML model that isolates points that look different from the rest.
    Features describe each day relative to its context, not just the raw number."""
    feats = pd.DataFrame({
        "vs_last_week": s / s.shift(7),
        "vs_28d_median": s / s.shift(1).rolling(28, min_periods=7).median(),
        "day_of_week": s.index.day_of_week,
    }).bfill()
    model = IsolationForest(contamination=contamination, random_state=0).fit(feats)
    return pd.Series(model.predict(feats) == -1, index=s.index)


def evaluate(flags, df):
    """Precision: of the alerts raised, how many were real? Recall: of the real problems, how many did we catch?"""
    flags = flags & ~df["date"].dt.strftime("%Y-%m-%d").isin(KNOWN_EVENTS).to_numpy()  # suppress planned promos
    truth = df["anomaly"].astype(bool).to_numpy()
    tp, fp, fn = int((flags & truth).sum()), int((flags & ~truth).sum()), int((~flags & truth).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"caught": tp, "missed": fn, "false_alarms": fp,
            "precision": round(precision, 2), "recall": round(recall, 2), "f1": round(f1, 2)}, flags


METHODS = {"Rolling z-score (median/MAD)": rolling_zscore, "Seasonal ARIMA interval": sarima_interval,
           "Isolation Forest": isolation_forest}


def run_all(df):
    s = df.set_index("date")["revenue_rm"]
    results, flags = {}, {}
    for name, fn in METHODS.items():
        results[name], flags[name] = evaluate(fn(s).to_numpy(), df)
    return results, flags


if __name__ == "__main__":
    df = pd.read_csv("data/daily_sales.csv", parse_dates=["date"])
    results, _ = run_all(df)
    print(json.dumps(results, indent=2))
    json.dump(results, open("results.json", "w"), indent=2)
