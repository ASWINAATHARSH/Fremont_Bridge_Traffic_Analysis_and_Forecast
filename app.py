"""Fremont Bridge dashboard. Started by main.py (streamlit run app.py)."""
import json
import os

import pandas as pd
import streamlit as st

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
st.set_page_config(page_title="Fremont Bridge - Insights & Forecast", layout="wide")


def path(name):
    return os.path.join(OUT, name)


def text(name):
    return open(path(name), encoding="utf-8").read()


if not os.path.exists(path("forecast_comparison.csv")):
    st.error("No results yet. Run `python main.py` (or run.sh / run.bat) first.")
    st.stop()

comp = pd.read_csv(path("forecast_comparison.csv"))
lb = pd.read_csv(path("validation_leaderboard.csv"), index_col=0)
daily = pd.read_csv(path("daily_imputed.csv"), parse_dates=["Date"], index_col="Date")
ins = json.load(open(path("insights_tables.json")))

st.title("Fremont Bridge bicycle and scooter crossings")
st.caption(f"Insights for {ins['span']} and a 7-day forecast for {comp['Date'].iloc[0]} to "
           f"{comp['Date'].iloc[-1]}")

k = st.columns(5)
k[0].metric("Avg weekday crossings", f"{ins['weekday_avg']:,.0f}")
k[1].metric("Avg weekend-day crossings", f"{ins['weekend_avg']:,.0f}")
k[2].metric("Weekday peaks", f"{ins['am_peak']} / {ins['pm_peak']}")
k[3].metric("Forecast week total", f"{comp['Best Model Forecast'].sum():,}",
            f"{comp['Best Model Forecast'].sum() - comp['Seasonal Naive Baseline'].sum():+,} vs naive")
k[4].metric("Days flagged is_imputed", f"{int(daily['is_imputed'].sum())}")

t1, t2, t3, t4 = st.tabs(["Task 1: Insights", "Task 2: Forecast", "Technical report", "Data and downloads"])

with t1:
    st.markdown(text("Task1_Insights_Report.md").split("![Insights overview]")[0])
    st.image(path("insights_overview.png"))

with t2:
    st.subheader("Forecast vs Seasonal Naive baseline")
    st.dataframe(comp, hide_index=True)
    st.image(path("forecast_chart.png"))
    st.subheader("Validation leaderboard (4 rolling 7-day windows)")
    st.dataframe(lb.round(2))
    st.subheader("Validation: actual vs predicted")
    val = pd.read_csv(path("validation_predictions.csv"), parse_dates=["Date"]).set_index("Date")
    st.line_chart(val.drop(columns=["fold", "is_imputed"]))

with t3:
    st.markdown(text("Task2_Technical_Report.md"))

with t4:
    st.subheader("Cleaned daily series (Date, Total, is_imputed)")
    days = st.slider("Days to show", 30, len(daily), min(365, len(daily)))
    st.line_chart(daily["Total"].tail(days))
    only = st.checkbox("Show only imputed days (is_imputed = 1)")
    st.dataframe(daily[daily["is_imputed"] == 1] if only else daily.tail(days))
    st.subheader("Missing-value audit")
    st.dataframe(pd.read_csv(path("missing_value_audit.csv")), hide_index=True)
    st.subheader("Downloads")
    for name in ["Task1_Insights_Report.html", "Task2_Technical_Report.html", "forecast_comparison.csv",
                 "validation_leaderboard.csv", "daily_imputed.csv", "hourly_imputed.csv"]:
        if os.path.exists(path(name)):
            st.download_button(name, open(path(name), "rb").read(), file_name=name)
