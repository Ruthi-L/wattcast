import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import (
    mean_absolute_error,
    confusion_matrix,
    precision_score,
    recall_score,
)

# 1. Load merged data in strict chronological order
df = pd.read_csv("merged.csv")
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

# 2. Heat-sensitivity curve: 1°C bins of temp_max
min_bin = int(np.floor(df["temp_max"].min()))
max_bin = int(np.ceil(df["temp_max"].max()))
bins = list(range(min_bin, max_bin + 2))  # 1°C wide bins

df["temp_bin"] = pd.cut(df["temp_max"], bins=bins, right=False)
bin_summary = (
    df.groupby("temp_bin", observed=False)
    .agg(mean_demand_MU=("demand", "mean"), count=("demand", "count"), mid_temp=("temp_max", "mean"))
    .reset_index()
)

print("=== 1°C TEMPERATURE BINS (AVERAGE DEMAND IN MU) ===")
print(bin_summary[bin_summary["count"] > 0][["temp_bin", "count", "mean_demand_MU"]].to_string(index=False))

# Plot 1°C heat-sensitivity curve
valid_bins = bin_summary[bin_summary["count"] >= 3].copy()
bin_centers = [interval.left + 0.5 for interval in valid_bins["temp_bin"]]

plt.figure(figsize=(9, 5))
plt.plot(bin_centers, valid_bins["mean_demand_MU"], marker="o", linewidth=2)
plt.title("Tamil Nadu Average Demand by 1°C Max Temperature Bin (Chennai)")
plt.xlabel("Temperature Bin Lower Edge / Center (°C)")
plt.ylabel("Mean Energy Met (MU)")
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("assets/heat_sensitivity.png", dpi=150)

# Inspect the plot or set a threshold (e.g. 32.0 or 33.0 °C) where demand rises more steeply
THRESHOLD_TEMP = 32.0  # Adjust after inspecting assets/heat_sensitivityy.png
df["dow"] = df["date"].dt.day_of_week
above_df = df[df["temp_max"] >= THRESHOLD_TEMP].copy()

X_heat = pd.get_dummies(above_df[["temp_max", "dow"]], columns=["dow"], drop_first=True)
y_heat = above_df["demand"]
heat_reg = LinearRegression().fit(X_heat, y_heat)
slope_per_c = float(heat_reg.coef_[0])

print(f"\n=== HEAT SENSITIVITY ABOVE {THRESHOLD_TEMP:.1f}°C ===")
print(f"Rows above threshold: {len(above_df)}")
print(f"Extra demand per +1°C (controlling for dow): {slope_per_c:.2f} MU/°C")
print("Caveat: single-city (Chennai) temperature proxy across sparse/non-consecutive dates in merged.csv.")

# 3. Day 2 features & 60-day holdout split for Peak-Day Alert
df["lag1"] = df["demand"].shift(1)
df["lag7"] = df["demand"].shift(7)
df["temp_lag1"] = df["temp_max"].shift(1)
df["temp_rolling3"] = df["temp_max"].rolling(window=3, min_periods=3).mean()

feature_cols = ["lag1", "lag7", "dow", "temp_max", "temp_lag1", "temp_rolling3"]
target_col = "demand"

data = df.dropna(subset=feature_cols + [target_col]).reset_index(drop=True)

HOLD_OUT_DAYS = 60
train_df = data.iloc[:-HOLD_OUT_DAYS].copy()
test_df = data.iloc[-HOLD_OUT_DAYS:].copy()

X_train, y_train = train_df[feature_cols], train_df[target_col]
X_test, y_test = test_df[feature_cols], test_df[target_col]

# Peak threshold from TRAINING period ONLY (90th percentile)
peak_cutoff_mu = float(np.quantile(y_train, 0.90))

# Best model from Day 2 holdout (HistGradientBoostingRegressor)
model = HistGradientBoostingRegressor(random_state=42)
model.fit(X_train, y_train)
test_pred = model.predict(X_test)

test_mae = float(mean_absolute_error(y_test, test_pred))
base_lag1_mae = float(mean_absolute_error(y_test, test_df["lag1"]))

y_true_peak = (y_test > peak_cutoff_mu).astype(int)
y_pred_alert = (test_pred > peak_cutoff_mu).astype(int)

cm = confusion_matrix(y_true_peak, y_pred_alert, labels=[0, 1])
prec = float(precision_score(y_true_peak, y_pred_alert, zero_division=0))
rec = float(recall_score(y_true_peak, y_pred_alert, zero_division=0))

print("\n=== PEAK-DAY ALERT EVALUATION (60-ROW TEST WINDOW) ===")
print(f"Training 90th percentile peak cutoff: {peak_cutoff_mu:.2f} MU")
print(f"Actual peak days in test window:     {int(y_true_peak.sum())} / {len(y_true_peak)}")
print(f"Predicted peak alerts in test set:   {int(y_pred_alert.sum())} / {len(y_pred_alert)}")
print(f"Test MAE (HGB vs lag1):              {test_mae:.2f} MU vs {base_lag1_mae:.2f} MU")
print(f"Precision:                           {prec:.2f}")
print(f"Recall:                              {rec:.2f}")
print("Confusion Matrix [rows=Actual 0/1, cols=Alert 0/1]:")
print(cm)

# Save confusion matrix / alert plot for README
fig, ax = plt.subplots(figsize=(5, 4))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(["No Alert (0)", "Peak Alert (1)"])
ax.set_yticklabels(["Not Peak (0)", "Actual Peak (1)"])
ax.set_xlabel("Predicted Alert")
ax.set_ylabel("Actual Peak (> Train P90)")
ax.set_title(f"Peak Alert CM (P={prec:.2f}, R={rec:.2f})")
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=12)
fig.colorbar(im, ax=ax)
plt.tight_layout()
plt.savefig("assets/peak_alert_confusion_matrix.png", dpi=150)

pd.DataFrame([{
    "threshold_temp_C": THRESHOLD_TEMP,
    "extra_demand_per_C_MU": round(slope_per_c, 2),
    "train_p90_peak_MU": round(peak_cutoff_mu, 2),
    "test_peak_days": int(y_true_peak.sum()),
    "test_alerts": int(y_pred_alert.sum()),
    "precision": round(prec, 2),
    "recall": round(rec, 2),
    "tn": int(cm[0, 0]),
    "fp": int(cm[0, 1]),
    "fn": int(cm[1, 0]),
    "tp": int(cm[1, 1]),
}]).to_csv("outputs/alert_and_heat_summary.csv", index=False)
