import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

# 1. Load merged data in chronological order
df = pd.read_csv("merged.csv")
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

# 2. Match Day 2 / Day 3 feature engineering
df["dow"] = df["date"].dt.day_of_week
df["lag1"] = df["demand"].shift(1)
df["lag7"] = df["demand"].shift(7)
df["temp_lag1"] = df["temp_max"].shift(1)
df["temp_rolling3"] = df["temp_max"].rolling(window=3, min_periods=3).mean()

feature_cols = ["lag1", "lag7", "dow", "temp_max", "temp_lag1", "temp_rolling3"]
target_col = "demand"

data = df.dropna(subset=feature_cols + [target_col]).reset_index(drop=True)

# 3. Use the same training split (everything except the last 60 rows)
HOLD_OUT_DAYS = 60
train_df = data.iloc[:-HOLD_OUT_DAYS].copy()

X_train = train_df[feature_cols]
y_train = train_df[target_col]

# 4. Compute peak threshold strictly from the training target
peak_cutoff_mu = float(np.quantile(y_train, 0.90))

# 5. Fit HistGradientBoostingRegressor
model = HistGradientBoostingRegressor(random_state=42)
model.fit(X_train, y_train)

# 6. Bundle model, metadata, and defaults into model.joblib
artifact = {
    "model": model,
    "feature_cols": feature_cols,
    "peak_cutoff_mu": peak_cutoff_mu,
    "defaults": {
        "lag1": float(train_df["lag1"].median()),
        "lag7": float(train_df["lag7"].median()),
        "temp_lag1": float(train_df["temp_lag1"].median()),
        "temp_rolling3": float(train_df["temp_rolling3"].median()),
    },
}

joblib.dump(artifact, "model.joblib")
print(f"Saved model.joblib | peak_cutoff_mu = {peak_cutoff_mu:.2f} MU")