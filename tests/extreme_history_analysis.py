import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit

print("=" * 55)
print("FLOODWATCH LK")
print("EXTREME EVENT HISTORY ANALYSIS")
print("=" * 55)

df = pd.read_csv("data/kelani_ml_dataset.csv")

df["date"] = pd.to_datetime(df["date"])
df["target_date"] = pd.to_datetime(df["target_date"])

df = df.sort_values("date").reset_index(drop=True)

# Reproduce the fifth walk-forward training period
tscv = TimeSeriesSplit(n_splits=5)
folds = list(tscv.split(df))

train_idx, test_idx = folds[4]

train = df.iloc[train_idx].copy()

# Identify peak event
peak_date = pd.Timestamp("2025-11-29")
peak_row = df[df["target_date"] == peak_date].iloc[0]

peak_change = (
    peak_row["target_discharge_next_day_m3s"]
    - peak_row["discharge_m3s"]
)

rain_cols = [
    c for c in df.columns
    if c.startswith("rainfall_")
    and c.endswith("_mm")
    and "_lag_" not in c
    and "_sum_" not in c
]

train["discharge_change"] = (
    train["target_discharge_next_day_m3s"]
    - train["discharge_m3s"]
)

train["five_city_rainfall_sum"] = train[rain_cols].sum(axis=1)

peak_rainfall = peak_row[rain_cols].sum()

print("\n1. TRAINING PERIOD")
print("--------------------------------")

print("Training Records:", len(train))
print("Training Start:", train["date"].min().date())
print("Training End:", train["date"].max().date())

print("\n2. DISCHARGE HISTORY")
print("--------------------------------")

print("Maximum Historical Discharge:",
      round(train["target_discharge_next_day_m3s"].max(), 2))

print("Maximum Historical Daily Increase:",
      round(train["discharge_change"].max(), 2))

print("95th Percentile Discharge:",
      round(train["target_discharge_next_day_m3s"].quantile(0.95), 2))

print("99th Percentile Discharge:",
      round(train["target_discharge_next_day_m3s"].quantile(0.99), 2))

print("\n3. EXTREME EVENT COUNTS")
print("--------------------------------")

print("Historical Discharge >= 500:",
      (train["target_discharge_next_day_m3s"] >= 500).sum())

print("Historical Discharge >= 800:",
      (train["target_discharge_next_day_m3s"] >= 800).sum())

print("Historical Daily Increase >= 100:",
      (train["discharge_change"] >= 100).sum())

print("Historical Daily Increase >= 200:",
      (train["discharge_change"] >= 200).sum())

print("Historical Daily Increase >= 400:",
      (train["discharge_change"] >= 400).sum())

print("\n4. NOVEMBER 2025 PEAK EVENT")
print("--------------------------------")

print("Actual Discharge:",
      round(peak_row["target_discharge_next_day_m3s"], 2))

print("Previous Discharge:",
      round(peak_row["discharge_m3s"], 2))

print("Actual Daily Increase:",
      round(peak_change, 2))

print("Five-city Rainfall Sum:",
      round(peak_rainfall, 2), "mm")

print("\n5. TRAINING RAINFALL COMPARISON")
print("--------------------------------")

print("Maximum Training Five-city Rainfall Sum:",
      round(train["five_city_rainfall_sum"].max(), 2), "mm")

print("95th Percentile Training Rainfall:",
      round(train["five_city_rainfall_sum"].quantile(0.95), 2), "mm")

print("99th Percentile Training Rainfall:",
      round(train["five_city_rainfall_sum"].quantile(0.99), 2), "mm")

print("\n6. CONCLUSION")

if peak_change > train["discharge_change"].max():
    print("Peak daily increase exceeds all training examples.")
else:
    print("Similar or larger daily increases exist in training data.")

if peak_rainfall > train["five_city_rainfall_sum"].max():
    print("Peak rainfall exceeds the training maximum.")
else:
    print("Peak rainfall is within the training range.")

print("\n===== EXTREME HISTORY ANALYSIS COMPLETED =====")
