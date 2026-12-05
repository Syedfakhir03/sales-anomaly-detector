"""Builds data/daily_sales.csv: 2 years of SYNTHETIC daily revenue for an online store,
with hand-placed anomalies (labelled, so we can measure detectors) and normal promo days.
Run: python data/make_sales.py"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(3)
days = pd.date_range("2024-01-01", "2025-12-31")
t = np.arange(len(days))
revenue = 40000.0 + 25 * t                                     # growth
revenue *= np.where(days.day_of_week >= 5, 1.25, 1.0)          # weekends
revenue *= 1 + 0.08 * np.sin(2 * np.pi * t / 365.25)           # yearly cycle
revenue *= rng.normal(1, 0.06, len(days))                      # daily noise

df = pd.DataFrame({"date": days, "revenue_rm": revenue, "anomaly": 0, "event": ""})

# Expected spikes: big sale days. Real, planned, NOT anomalies.
for d in ["2024-11-11", "2024-12-12", "2025-11-11", "2025-12-12"]:
    df.loc[df.date == d, ["revenue_rm", "event"]] = [df.loc[df.date == d, "revenue_rm"].iloc[0] * 3.5, "promo"]

# Real problems we want to catch (anomaly = 1).
problems = {
    "2024-03-14": (0.35, "payment gateway outage"),
    "2024-06-02": (0.55, "checkout bug after app release"),
    "2024-08-20": (2.2, "bot / fraud order burst"),
    "2024-10-05": (0.50, "data pipeline lost half the rows"),
    "2025-01-17": (1.9, "duplicate orders loaded twice"),
    "2025-04-09": (0.40, "payment gateway outage"),
    "2025-07-23": (0.80, "courier API down, orders paused"),
    "2025-09-30": (1.3, "pricing error (items sold too cheap)"),
}
for d, (factor, why) in problems.items():
    i = df.index[df.date == d][0]
    df.loc[i, ["revenue_rm", "anomaly", "event"]] = [df.at[i, "revenue_rm"] * factor, 1, why]

df["revenue_rm"] = df["revenue_rm"].round(2)
df.to_csv("data/daily_sales.csv", index=False)
print(f"Wrote data/daily_sales.csv: {len(df)} days, {df.anomaly.sum()} labelled anomalies, 4 promo days")
