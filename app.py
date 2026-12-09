import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.title("WattCast — Tamil Nadu Electricity Demand & Heat Sensitivity")

@st.cache_data
def load_assets():
    merged = pd.read_csv("merged.csv")
    merged["date"] = pd.to_datetime(merged["date"])
    merged = merged.sort_values("date").reset_index(drop=True)
    bundle = joblib.load("model.joblib")
    return merged, bundle

df, bundle = load_assets()
model = bundle["model"]
peak_cutoff_mu = float(bundle["peak_cutoff_mu"])

dow_map = {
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
selected_dow_label = st.selectbox("Day of Week", list(dow_map.keys()), index=0)
selected_dow = dow_map[selected_dow_label]

def predict_demand(temp_val: float, dow_val: int) -> float:
    row = pd.DataFrame([{
        "lag1": bundle["default_lag1"],
        "lag7": bundle["default_lag7"],
        "dow": dow_val,
        "temp_max": temp_val,
        "temp_lag1": bundle["default_temp_lag1"],
        "temp_rolling3": (bundle["default_temp_rolling3"] * 2 + temp_val) / 3.0,
    }])[bundle["feature_cols"]]
    return float(model.predict(row)[0])

pred_mu = predict_demand(selected_temp, selected_dow)
hotter_mu = predict_demand(selected_temp + 2.0, selected_dow)
delta_2c = hotter_mu - pred_mu
peak_status = "HIGH (Peak Alert)" if pred_mu > peak_cutoff_mu else "Normal"

st.metric("Predicted Demand (MU)", f"{pred_mu:.2f} MU")
st.metric("Peak-Day Risk", f"{peak_status} (Cutoff: {peak_cutoff_mu:.2f} MU)")
st.metric("What If +2°C Hotter?", f"{hotter_mu:.2f} MU", delta=f"{delta_2c:+.2f} MU")

# Heat-sensitivity chart (1°C bins)
bins = list(range(int(np.floor(df["temp_max"].min())), int(np.ceil(df["temp_max"].max())) + 2))
binned = df.copy()
binned["temp_bin"] = pd.cut(binned["temp_max"], bins=bins, right=False)
sens_df = (
    binned.groupby("temp_bin", observed=False)["demand"]
    .mean()
    .dropna()
    .reset_index()
)
sens_df["temp_c"] = [iv.left + 0.5 for iv in sens_df["temp_bin"]]
sens_chart = sens_df.set_index("temp_c")[["demand"]].rename(columns={"demand": "Mean Demand (MU)"})

st.line_chart(sens_chart)