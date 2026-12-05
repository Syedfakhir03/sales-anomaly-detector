import os
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from alert import write_alert
from detect import DATASETS, KNOWN_EVENTS, METHODS, load, run_all

st.set_page_config(page_title="Sales Anomaly Detector", page_icon="🚨", layout="wide")
st.title("🚨 Daily Sales Anomaly Detector")

name = st.radio("Dataset", list(DATASETS), horizontal=True)
if not os.path.exists(DATASETS[name][0]):
    st.warning("Real data not downloaded yet. Run `python data/fetch_uci_online_retail.py` once, then reload.")
    st.stop()
df, currency, period = load(name)
df["event"] = df["event"].fillna("") if "event" in df else ""
results, flags = st.cache_data(run_all)(df, period)

if results:
    st.subheader("Scorecard (against 8 labelled problems)")
    st.dataframe(pd.DataFrame(results).T, width="stretch")
else:
    st.caption("Real data has no labels, so there is no scorecard: review the alerts below like an analyst would.")

method = st.radio("Show alerts from", list(METHODS), index=1, horizontal=True)
flagged = df[flags[method]]

fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(df["date"], df["revenue"], lw=0.8, color="#888", label="Daily revenue")
ax.scatter(flagged["date"], flagged["revenue"], color="red", zorder=3, label="Alert")
promos = df[df["date"].dt.strftime("%Y-%m-%d").isin(KNOWN_EVENTS)]
if len(promos):
    ax.scatter(promos["date"], promos["revenue"], color="green", marker="^", zorder=3, label="Planned promo (ignored)")
ax.set_ylabel(f"Revenue ({currency})"); ax.legend(); st.pyplot(fig)

st.subheader(f"{len(flagged)} alerts")
cols = ["date", "revenue"] + (["event"] if results else [])
st.dataframe(flagged.assign(date=flagged["date"].dt.date)[cols]
             .rename(columns={"event": "true cause (hidden from the model)"}), hide_index=True)

if len(flagged):
    day = st.selectbox("Write an alert for", flagged["date"].dt.date)
    i = df.index[df["date"].dt.date == day][0]
    expected = df["revenue"].iloc[max(0, i - 28):i].median()  # simple reference: median of the last 4 weeks
    st.info(f"**{name}**\n\n" + write_alert(day, df.at[i, "revenue"], expected, method, currency))
