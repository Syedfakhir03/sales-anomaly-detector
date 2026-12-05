import os
import altair as alt
import pandas as pd
import streamlit as st
from alert import write_alert
from detect import DATASETS, KNOWN_EVENTS, METHODS, load, run_all

st.set_page_config(page_title="Sales Anomaly Detector", page_icon="🚨", layout="wide")
st.title("🚨 Daily Sales Anomaly Detector")
st.caption("Catch outages, bot orders and data glitches early, without alerting on planned sale days like 11.11 and 12.12.")

with st.sidebar:
    st.header("⚙️ Settings")
    name = st.radio("Dataset", list(DATASETS))
    method = st.radio("Detector", list(METHODS), index=1)
    st.caption("Tip: drag on the chart to zoom, scroll to zoom in and out, hover a point for details.")

if not os.path.exists(DATASETS[name][0]):
    st.warning("Real data not downloaded yet. Run `python data/fetch_uci_online_retail.py` once, then reload.")
    st.stop()
df, currency, period = load(name)
df["event"] = df["event"].fillna("") if "event" in df else ""
results, flags = st.cache_data(run_all)(df, period)
df["status"] = "Normal"
df.loc[df["date"].dt.strftime("%Y-%m-%d").isin(KNOWN_EVENTS), "status"] = "Planned promo (ignored)"
df.loc[flags[method], "status"] = "Alert"
flagged = df[flags[method]]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Days analysed", f"{len(df):,}")
c2.metric("Alerts raised", len(flagged), f"{len(flagged) / len(df):.1%} of days", delta_color="off")
c3.metric("Total revenue", f"{currency} {df['revenue'].sum() / 1e6:,.1f}M")
if results:
    c4.metric("Precision / Recall", f"{results[method]['precision']:.2f} / {results[method]['recall']:.2f}")
else:
    c4.metric("Labels", "None (real data)")

colors = alt.Scale(domain=["Normal", "Alert", "Planned promo (ignored)"], range=["#4c78a8", "#ff4b4b", "#2ecc71"])
base = alt.Chart(df).encode(x=alt.X("date:T", title=None))
line = base.mark_line(color="#8892b0", strokeWidth=1).encode(y=alt.Y("revenue:Q", title=f"Revenue ({currency})"))
points = base.transform_filter(alt.datum.status != "Normal").mark_point(filled=True, size=90).encode(
    y="revenue:Q", color=alt.Color("status:N", scale=colors, title=None, legend=alt.Legend(orient="top")),
    shape=alt.Shape("status:N", scale=alt.Scale(domain=["Alert", "Planned promo (ignored)"], range=["circle", "triangle-up"]), legend=None),
    tooltip=[alt.Tooltip("date:T"), alt.Tooltip("revenue:Q", format=",.0f"), "status:N"] + (["event:N"] if results else []))
st.altair_chart((line + points).properties(height=380).interactive(bind_y=False), width="stretch")

tab_alerts, tab_score, tab_week = st.tabs(["🔔 Alerts", "🏆 Scorecard", "📅 Weekly pattern"])
with tab_alerts:
    left, right = st.columns([1, 1])
    cols = ["date", "revenue"] + (["event"] if results else [])
    left.dataframe(flagged.assign(date=flagged["date"].dt.date)[cols]
                   .rename(columns={"event": "true cause (hidden from the model)"}), hide_index=True, width="stretch")
    if len(flagged):
        day = right.selectbox("Write an alert for", flagged["date"].dt.date)
        i = df.index[df["date"].dt.date == day][0]
        expected = df["revenue"].iloc[max(0, i - 28):i].median()  # simple reference: median of the last 4 weeks
        right.info(f"**{name}**\n\n" + write_alert(day, df.at[i, "revenue"], expected, method, currency))
with tab_score:
    if results:
        score = pd.DataFrame(results).T.reset_index(names="detector")
        st.dataframe(score, hide_index=True, width="stretch")
        long = score.melt("detector", ["precision", "recall", "f1"], var_name="metric")
        long["metric"] = long["metric"].str.capitalize().replace({"F1": "F1"})
        bars = alt.Chart(long).encode(
            y=alt.Y("metric:N", title=None, sort=["Precision", "Recall", "F1"], axis=alt.Axis(labelFontSize=13)),
            yOffset=alt.YOffset("detector:N", sort=list(METHODS)),
            x=alt.X("value:Q", scale=alt.Scale(domain=[0, 1.08], nice=False), title=None,
                    axis=alt.Axis(values=[0, 0.25, 0.5, 0.75, 1], format=".2f")),
            color=alt.Color("detector:N", sort=list(METHODS), title=None, scale=alt.Scale(range=["#5b6b8c", "#ff6b35", "#4cc9f0"]),
                            legend=alt.Legend(orient="top", direction="horizontal", labelLimit=300, labelFontSize=12)),
            tooltip=["detector:N", "metric:N", alt.Tooltip("value:Q", format=".2f")])
        chart = bars.mark_bar(height=14, cornerRadiusEnd=3) + bars.mark_text(align="left", dx=4, fontSize=12).encode(
            text=alt.Text("value:Q", format=".2f"), color=alt.value("#f5f6fa"))
        st.altair_chart(chart.properties(height=300), width="stretch")
    else:
        st.info("Real data has no incident labels, so there is no scorecard. Review the alerts like an analyst would.")
with tab_week:
    st.caption("Why seasonality matters: revenue depends on the day of the week, which a naive detector ignores.")
    st.altair_chart(alt.Chart(df.assign(day=df["date"].dt.day_name())).mark_boxplot(color="#ff6b35").encode(
        x=alt.X("day:N", sort=["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"], title=None),
        y=alt.Y("revenue:Q", title=f"Revenue ({currency})")).properties(height=320), width="stretch")
