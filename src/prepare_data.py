import pandas as pd
import requests
import matplotlib.pyplot as plt

# ----------------------------------------------------------------- EDIT THESE
DEMAND_FILE = "elec_data.csv"     # CSV filename inside ~/Downloads/wattcast
STATE_COL = "State"                # Column holding the state name (set to None if TN-only)
DATE_COL = "Date"                  # Column holding the date
VALUE_COL = "Energy Met"           # Column holding daily energy supplied / demand
STATE_NAME = "Tamil Nadu"
START_FILTER = None                # Optional: e.g. "2024-01-01" to keep ~1 year
END_FILTER = None                  # Optional: e.g. "2024-12-31"
LAT, LON = 13.0827, 80.2707        # Chennai
# ---------------------------------------------------------------------------


def get_temperature(lat, lon, start, end):
    """Fetch daily maximum temperature from Open-Meteo's historical archive API."""
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start,
        "end_date": end,
        "daily": "temperature_2m_max",
        "timezone": "Asia/Kolkata",
    }
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    daily = resp.json()["daily"]
    return pd.DataFrame({
        "date": pd.to_datetime(daily["time"]),
        "temp_max": daily["temperature_2m_max"],
    })


demand = pd.read_csv(DEMAND_FILE)
print("Columns:", demand.columns.tolist())
print(demand.head(5))

if DATE_COL in demand.columns and VALUE_COL in demand.columns and (STATE_COL is None or STATE_COL in demand.columns):
    if STATE_COL is not None:
        sub = demand[demand[STATE_COL].astype(str).str.contains(STATE_NAME, case=False, na=False)].copy()
    else:
        sub = demand.copy()

    sub["date"] = pd.to_datetime(sub[DATE_COL], dayfirst=True, errors="coerce")
    sub["demand"] = pd.to_numeric(sub[VALUE_COL], errors="coerce")
    sub = sub.dropna(subset=["date", "demand"]).sort_values("date")

    if START_FILTER:
        sub = sub[sub["date"] >= pd.to_datetime(START_FILTER)]
    if END_FILTER:
        sub = sub[sub["date"] <= pd.to_datetime(END_FILTER)]

    tn = sub.groupby("date", as_index=False)["demand"].mean().sort_values("date").reset_index(drop=True)
    print(f"Tamil Nadu rows: {len(tn)} | Range: {tn['date'].min().date()} to {tn['date'].max().date()}")

    if len(tn) > 0:
        temp = get_temperature(LAT, LON, str(tn["date"].min().date()), str(tn["date"].max().date()))
        df = tn.merge(temp, on="date", how="inner")
        print(f"Merged rows: {len(df)} | Missing temp_max: {df['temp_max'].isna().sum()}")

        df["dow"] = df["date"].dt.day_of_week
        df["lag1"] = df["demand"].shift(1)
        df["lag7"] = df["demand"].shift(7)

        test = df.dropna().tail(60)
        mae_lag1 = (test["demand"] - test["lag1"]).abs().mean()
        mae_lag7 = (test["demand"] - test["lag7"]).abs().mean()

        print(f"Baseline MAE (yesterday / lag1):          {mae_lag1:.2f}")
        print(f"Baseline MAE (same weekday last wk / lag7): {mae_lag7:.2f}")

        plt.figure(figsize=(8, 5))
        plt.scatter(df["temp_max"], df["demand"], alpha=0.65, edgecolors="k", linewidth=0.4)
        plt.title("Tamil Nadu Daily Demand vs. Chennai Max Temperature")
        plt.xlabel("Chennai Daily Max Temperature (°C)")
        plt.ylabel(f"{VALUE_COL}")
        plt.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig("demand_vs_temp.png", dpi=150)

        df.to_csv("merged.csv", index=False)
        print("Saved merged.csv and demand_vs_temp.png")