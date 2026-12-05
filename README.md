# 🚨 Daily Sales Anomaly Detector

Catches days when an online store's revenue behaves strangely, such as payment outages, checkout bugs, bot orders, duplicate data loads or pricing errors, **without** raising alarms on planned sale days like 11.11 and 12.12.

It compares three detectors, from simple to stronger. It runs on two datasets:

- **Synthetic store data with 8 labelled problems.** We know the right answers, so each detector gets a scorecard.
- **Real data:** [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) from the UCI Machine Learning Repository (CC BY 4.0). It has about 1 million real transactions from a UK online retailer, Dec 2009 to Dec 2011, turned into daily revenue. There are no labels, so here you review the alerts the way an analyst would. It then writes a short alert for any flagged day (with Gemini if you have a key, otherwise a template).

## Results

| Detector | Caught (of 8) | False alarms | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Rolling z-score (median/MAD, 28 days) | 6 | 37 | 0.14 | 0.75 | 0.24 |
| **Seasonal ARIMA, 99% prediction interval** | **6** | **0** | **1.00** | **0.75** | **0.86** |
| Isolation Forest (context features) | 6 | 1 | 0.86 | 0.75 | 0.80 |

**What this shows:** the simple rolling z-score ignores the weekly pattern, so normal weekends look "unusual" and it floods the team with false alarms. Seasonal ARIMA knows about weekdays and trend, so it raises no false alarms. No method caught the two subtlest problems: a 20% dip from a courier outage and a 30% rise from a pricing error. Small changes like these are hard to separate from normal noise.

## How it works

- `data/make_sales.py`: builds **synthetic** daily revenue (growth, weekends, a yearly cycle and noise), adds 4 promo days, and injects 8 labelled problems. Because the data is synthetic, we know the ground truth and can score each method.
- `detect.py`: the three detectors and the scorecard.
  - **Rolling z-score:** distance from the 28-day median, in robust standard deviations (MAD).
  - **Seasonal ARIMA (SARIMAX):** one-step-ahead forecasts on log revenue with weekly seasonality. A day is flagged when it falls outside the 99% interval.
  - **Isolation Forest:** features are revenue vs last week, revenue vs the 28-day median, and day of week.
  - **Known-events calendar:** promo days are removed from alerts, because the business already expects them.
- `data/fetch_uci_online_retail.py`: downloads the real dataset, removes cancelled invoices (`C...`), returns and zero-price rows, and sums `Quantity × Price` per day. Only trading days are kept: the shop is closed on Saturdays and over Christmas, and a closed day isn't an anomaly. That's why the real data uses a 6-day weekly season instead of 7.
- `alert.py`: turns a flagged day into a short Slack-style alert.
- `app.py`: a Streamlit dashboard with the scorecard, a chart with alerts and promo days, the alert list, and the alert writer.

## Run it

```bash
pip install -r requirements.txt
python detect.py                          # synthetic data: prints the scorecard, writes results.json
python data/fetch_uci_online_retail.py    # one-time: downloads the real UCI data (~45 MB) -> data/uci_daily_sales.csv
python detect.py --real                   # real data: lists each detector's alert days
streamlit run app.py                      # pick either dataset in the app
python test_detect.py
```
Optional: `export GEMINI_API_KEY=...` (free at https://aistudio.google.com/apikey) for LLM-written alerts.

## Limitations

- The scorecard comes from synthetic data with planted problems. The real UCI data has no incident labels, so its alerts have to be checked by hand, for example against UK holidays or known stock-take days.
- ARIMA is fitted once on the full history. In production you would refit regularly and score only new days.
- Next steps: try Google's TimesFM forecaster or BigQuery ML `ARIMA_PLUS` + `ML.DETECT_ANOMALIES` on real GA4 or BigQuery data, and add per-category or per-payment-method series to find *where* a drop happened.
