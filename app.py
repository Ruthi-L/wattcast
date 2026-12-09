import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.title("WattCast — Tamil Nadu Electricity Demand & Heat Sensitivity")


@st.cache_data
def load_data():
    df = pd.read_csv("merged.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


@st.cache_data
def load_bundle():
    return joblib.load("model.joblib")


df = load_data()
bundle = load_bundle()

model = bundle["model"]
feature_cols = bundle["feature_cols"]
peak_cutoff_mu = float(bundle["peak_cutoff_mu"])
defaults = bundle["defaults"]

dow_options = {
    "Monday": 0,
    "Tuesday": 1,
    "Wednesday": 2,
    "Thursday": 3,
    "Friday": 4,
    "Saturday": 5,
    "Sunday": 6,
}

temp_min = float(np.floor(df["temp_max"].min()))
temp_max = float(np.ceil(df["temp_max"].max()))

selected_temp = st.slider(
    "Max Temperature (°C)",
    min_value=temp_min,
    max_value=temp_max,
    value=33.0,
    step=0.5,
)
selected_day_label = st.selectbox("Day of Week", list(dow_options.keys()), index=0)
selected_dow = dow_options[selected_day_label]


def predict_for_temp(temp_c: float) -> float:
    # Keep 3-day rolling mean consistent with the selected temperature and prior 2-day default
    rolling3 = (defaults["temp_lag1"] + defaults["temp_rolling3"] + temp_c) / 3.0
    row = pd.DataFrame(
        [
            {
                "lag1": defaults["lag1"],
                "lag7": defaults["lag7"],
                "dow": selected_dow,
                "temp_max": temp_c,
                "temp_lag1": defaults["temp_lag1"],
                "temp_rolling3": rolling3,
            }
        ]
    )[feature_cols]
    return float(model.predict(row)[0])


pred_mu = predict_for_temp(selected_temp)
hotter_2c_mu = predict_for_temp(selected_temp + 2.0)
diff_2c_mu = hotter_2c_mu - pred_mu

is_peak = pred_mu > peak_cutoff_mu
risk_label = "HIGH RISK (Peak Alert)" if is_peak else "Normal"

st.metric("Predicted Demand", f"{pred_mu:.2f} MU")
st.metric("Peak-Day Risk", f"{risk_label} (90th pct: {peak_cutoff_mu:.2f} MU)")
st.metric("What If +2°C Hotter?", f"{hotter_2c_mu:.2f} MU", delta=f"{diff_2c_mu:+.2f} MU")

# 1°C temperature-bin heat sensitivity line chart
min_bin = int(np.floor(df["temp_max"].min()))
max_bin = int(np.ceil(df["temp_max"].max()))
bins = list(range(min_bin, max_bin + 2))

binned_df = df.copy()
binned_df["temp_bin"] = pd.cut(binned_df["temp_max"], bins=bins, right=False)
heat_curve = (
    binned_df.groupby("temp_bin", observed=False)["demand"]
    .mean()
    .dropna()
    .reset_index()
)
heat_curve["bin_center_c"] = [interval.left + 0.5 for interval in heat_curve["temp_bin"]]
chart_data = heat_curve.set_index("bin_center_c")[["demand"]].rename(
    columns={"demand": "Average Demand (MU)"}
)

st.line_chart(chart_data)