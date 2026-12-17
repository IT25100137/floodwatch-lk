import pandas as pd
import numpy as np

pred = pd.read_csv("docs/walk_forward_predictions.csv")
ml = pd.read_csv("data/kelani_ml_dataset.csv")

pred["date"] = pd.to_datetime(pred["date"])
ml["date"] = pd.to_datetime(ml["date"])
ml["target_date"] = pd.to_datetime(ml["target_date"])

df = pred.merge(
    ml,
    on="date",
    how="left"
)

df["error"] = (
    df["rf_prediction"] - df["actual_discharge"]
)

peak_idx = df["actual_discharge"].idxmax()
peak = df.loc[peak_idx]

peak_date = peak["target_date"]

print("=" * 55)
print("FLOODWATCH LK")
print("PEAK EVENT INVESTIGATION")
print("=" * 55)

print("\nPEAK EVENT")
print("Date:", peak_date.date())
print("Actual:", round(peak["actual_discharge"], 2))
print("AI Prediction:", round(peak["rf_prediction"], 2))
print("Baseline:", round(peak["baseline_prediction"], 2))
print("Error:", round(peak["error"], 2))

# Rainfall columns
rain_cols = [
    c for c in ml.columns
    if c.startswith("rainfall_") and c.endswith("_mm")
]

# Seven days before and after peak
start = peak_date - pd.Timedelta(days=7)
end = peak_date + pd.Timedelta(days=7)

event = df[
    (df["target_date"] >= start) &
    (df["target_date"] <= end)
].copy()

columns = [
    "target_date",
    "discharge_m3s",
    "discharge_lag_1d",
    "discharge_lag_2d"
] + rain_cols + [
    "actual_discharge",
    "rf_prediction",
    "baseline_prediction",
    "error"
]

print("\nPEAK EVENT - 15 DAY CONTEXT")
print("-" * 55)

print(
    event[columns]
    .round(2)
    .to_string(index=False)
)

# Save investigation
event[columns].to_csv(
    "docs/peak_event_context.csv",
    index=False
)

print("\nSaved:")
print("docs/peak_event_context.csv")

print("\n===== PEAK INVESTIGATION COMPLETED =====")
