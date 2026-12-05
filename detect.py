"""Three ways to flag unusual sales days, from simplest to smartest, plus a scorecard.
Run: python detect.py            (synthetic data with labelled problems -> scorecard)
     python detect.py --real     (real UCI data, run data/fetch_uci_online_retail.py first -> alert list)"""
import json
import sys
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


def sarima_interval(s, alpha=0.01, period=7):
    """Method 2: a seasonal ARIMA model forecasts each day from the days before it (weekly pattern included).
    Flag the day if the actual value falls outside the 99% prediction interval."""
    log_s = np.log(s.to_numpy())  # log: a 50% drop counts the same on a big day as on a small day
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = SARIMAX(log_s, order=(1, 1, 1), seasonal_order=(1, 0, 1, period)).fit(disp=False)
    lower, upper = fit.get_prediction().conf_int(alpha=alpha).T
    flags = (log_s < lower) | (log_s > upper)
    flags[:14] = False  # the model needs a couple of weeks to warm up
    return pd.Series(flags, index=s.index)


def isolation_forest(s, contamination=0.015, period=7):
    """Method 3: an ML model that isolates points that look different from the rest.
    Features describe each day relative to its context, not just the raw number."""
    feats = pd.DataFrame({
        "vs_last_week": s / s.shift(period),
        "vs_28d_median": s / s.shift(1).rolling(28, min_periods=7).median(),
        "day_of_week": pd.DatetimeIndex(s.index).day_of_week,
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

DATASETS = {
    # name: (file, currency, rows per week). The UCI shop trades ~6 days a week (closed Saturdays).
    "Synthetic store (labelled problems)": ("data/daily_sales.csv", "RM", 7),
    "UCI Online Retail II (real, UK)": ("data/uci_daily_sales.csv", "GBP", 6),
}


def load(name):
    path, currency, period = DATASETS[name]
    df = pd.read_csv(path, parse_dates=["date"]).rename(columns={"revenue_rm": "revenue"})
    return df, currency, period


def run_all(df, period=7):
    """Flags from every method. Scores them only when the data has true labels (the synthetic set)."""
    s = df.set_index("date")["revenue"]
    flags = {"Rolling z-score (median/MAD)": rolling_zscore(s).to_numpy(),
             "Seasonal ARIMA interval": sarima_interval(s, period=period).to_numpy(),
             "Isolation Forest": isolation_forest(s, period=period).to_numpy()}
    if "anomaly" not in df:
        return None, flags
    results = {}
    for name in flags:
        results[name], flags[name] = evaluate(flags[name], df)
    return results, flags


if __name__ == "__main__":
    name = list(DATASETS)[1 if "--real" in sys.argv else 0]
    df, currency, period = load(name)
    results, flags = run_all(df, period)
    if results:
        print(json.dumps(results, indent=2))
        json.dump(results, open("results.json", "w"), indent=2)
    else:
        for method, f in flags.items():
            print(f"{method}: {f.sum()} alerts -> {', '.join(df.loc[f, 'date'].dt.strftime('%Y-%m-%d'))}")
