import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from alert import write_alert
from detect import KNOWN_EVENTS, METHODS, run_all

st.set_page_config(page_title="Sales Anomaly Detector", page_icon="🚨", layout="wide")
st.title("🚨 Daily Sales Anomaly Detector")
st.caption("Three detectors compared on 2 years of daily revenue. Planned promo days (11.11, 12.12) are not treated as alerts.")

df = pd.read_csv("data/daily_sales.csv", parse_dates=["date"]).fillna({"event": ""})
results, flags = st.cache_data(run_all)(df)

st.subheader("Scorecard (against 8 labelled real problems)")
st.dataframe(pd.DataFrame(results).T, width='stretch')

method = st.radio("Show alerts from", list(METHODS), index=1, horizontal=True)
flagged = df[flags[method]]

fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(df["date"], df["revenue_rm"], lw=0.8, color="#888", label="Daily revenue")
ax.scatter(flagged["date"], flagged["revenue_rm"], color="red", zorder=3, label="Alert")
promos = df[df["date"].dt.strftime("%Y-%m-%d").isin(KNOWN_EVENTS)]
ax.scatter(promos["date"], promos["revenue_rm"], color="green", marker="^", zorder=3, label="Planned promo (ignored)")
ax.set_ylabel("Revenue (RM)"); ax.legend(); st.pyplot(fig)

st.subheader(f"{len(flagged)} alerts")
st.dataframe(flagged.assign(date=flagged["date"].dt.date)[["date", "revenue_rm", "event"]]
             .rename(columns={"event": "true cause (hidden from the model)"}), hide_index=True)

if len(flagged):
    day = st.selectbox("Write an alert for", flagged["date"].dt.date)
    i = df.index[df["date"].dt.date == day][0]
    expected = df["revenue_rm"].iloc[max(0, i - 28):i].median()  # simple reference: median of the last 4 weeks
    st.info(write_alert(day, df.at[i, "revenue_rm"], expected, method))
