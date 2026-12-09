import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

df = pd.read_csv("merged.csv")
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

df["dow"] = df["date"].dt.day_of_week
df["lag1"] = df["demand"].shift(1)
df["lag7"] = df["demand"].shift(7)
df["temp_lag1"] = df["temp_max"].shift(1)
df["temp_rolling3"] = df["temp_max"].rolling(window=3, min_periods=3).mean()

feature_cols = ["lag1", "lag7", "dow", "temp_max", "temp_lag1", "temp_rolling3"]
target_col = "demand"

data = df.dropna(subset=feature_cols + [target_col]).reset_index(drop=True)
train_df = data.iloc[:-60].copy()

peak_cutoff_mu = float(np.quantile(train_df[target_col], 0.90))

model = HistGradientBoostingRegressor(random_state=42)
model.fit(train_df[feature_cols], train_df[target_col])

joblib.dump(
    {
        "model": model,
        "feature_cols": feature_cols,
        "peak_cutoff_mu": peak_cutoff_mu,
        "default_lag1": float(data["lag1"].median()),
        "default_lag7": float(data["lag7"].median()),
        "default_temp_lag1": float(data["temp_max"].median()),
        "default_temp_rolling3": float(data["temp_max"].median()),
    },
    "model.joblib",
)
print(f"Saved model.joblib (peak cutoff: {peak_cutoff_mu:.2f} MU)")