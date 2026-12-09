import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error

# 1. Load merged data in strict chronological order
df = pd.read_csv("merged.csv")
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

# 2. Engineer features (only information available at prediction time)
df["lag1"] = df["demand"].shift(1)
df["lag7"] = df["demand"].shift(7)
df["dow"] = df["date"].dt.day_of_week
df["temp_lag1"] = df["temp_max"].shift(1)
df["temp_rolling3"] = df["temp_max"].rolling(window=3, min_periods=3).mean()

feature_cols = ["lag1", "lag7", "dow", "temp_max", "temp_lag1", "temp_rolling3"]
target_col = "demand"

data = df.dropna(subset=feature_cols + [target_col]).reset_index(drop=True)

# 3. Last 60 days holdout evaluation
HOLD_OUT_DAYS = 60
train_df = data.iloc[:-HOLD_OUT_DAYS].copy()
test_df = data.iloc[-HOLD_OUT_DAYS:].copy()

X_train, y_train = train_df[feature_cols], train_df[target_col]
X_test, y_test = test_df[feature_cols], test_df[target_col]

models = {
    "LinearRegression": LinearRegression(),
    "HistGradientBoosting": HistGradientBoostingRegressor(random_state=42),
}

rows = []
for name, pred in [
    ("Baseline: lag1 (yesterday)", test_df["lag1"].to_numpy()),
    ("Baseline: lag7 (same weekday last wk)", test_df["lag7"].to_numpy()),
]:
    rows.append({
        "Model": name,
        "60d_MAE_MU": round(float(mean_absolute_error(y_test, pred)), 2),
        "60d_MAPE_%": round(float(mean_absolute_percentage_error(y_test, pred) * 100), 2),
    })

fitted_preds = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    fitted_preds[name] = pred
    rows.append({
        "Model": name,
        "60d_MAE_MU": round(float(mean_absolute_error(y_test, pred)), 2),
        "60d_MAPE_%": round(float(mean_absolute_percentage_error(y_test, pred) * 100), 2),
    })

# 4. 5-fold TimeSeriesSplit cross-validation (training always precedes validation)
tscv = TimeSeriesSplit(n_splits=5)
X_all = data[feature_cols]
y_all = data[target_col]

cv_scores = {}
for name in models:
    fold_mae, fold_mape = [], []
    for tr_idx, va_idx in tscv.split(X_all):
        m = LinearRegression() if name == "LinearRegression" else HistGradientBoostingRegressor(random_state=42)
        m.fit(X_all.iloc[tr_idx], y_all.iloc[tr_idx])
        p = m.predict(X_all.iloc[va_idx])
        fold_mae.append(mean_absolute_error(y_all.iloc[va_idx], p))
        fold_mape.append(mean_absolute_percentage_error(y_all.iloc[va_idx], p) * 100)
    cv_scores[name] = (
        round(float(np.mean(fold_mae)), 2),
        round(float(np.mean(fold_mape)), 2),
    )

for r in rows:
    if r["Model"] in cv_scores:
        r["CV5_MAE_MU"] = cv_scores[r["Model"]][0]
        r["CV5_MAPE_%"] = cv_scores[r["Model"]][1]
    else:
        r["CV5_MAE_MU"] = "-"
        r["CV5_MAPE_%"] = "-"

results_df = pd.DataFrame(rows)
print("\n=== MODEL COMPARISON TABLE ===")
print(results_df.to_string(index=False))
results_df.to_csv("outputs/backtest_results.csv", index=False)

# 5. Plot predicted vs actual on the last 60 days
best_pred = fitted_preds["HistGradientBoosting"]
plt.figure(figsize=(10, 5))
plt.plot(test_df["date"], y_test, label="Actual Demand (MU)", marker="o", markersize=3)
plt.plot(test_df["date"], best_pred, label="HistGradientBoosting Pred (MU)", linestyle="--", marker="x", markersize=3)
plt.title("WattCast: Last 60 Days Actual vs. Predicted Demand (Tamil Nadu)")
plt.xlabel("Date")
plt.ylabel("Energy Met (MU)")
plt.legend()
plt.xticks(rotation=30)
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("assets/pred_vs_actual.png", dpi=150)

# 6. Top 5 worst error days in the 60-day test window
test_diag = test_df.copy()
test_diag["pred_hgb"] = best_pred
test_diag["abs_err_MU"] = (test_diag["demand"] - test_diag["pred_hgb"]).abs()
worst5 = test_diag.sort_values("abs_err_MU", ascending=False).head(5)

print("\n=== TOP 5 WORST DAYS (60-DAY TEST) ===")
print(worst5[["date", "demand", "pred_hgb", "abs_err_MU", "temp_max", "dow"]].to_string(index=False))