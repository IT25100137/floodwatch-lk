import pandas as pd
import numpy as np

print("=" * 55)
print("FLOODWATCH LK")
print("PEAK DISCHARGE ERROR ANALYSIS")
print("=" * 55)

df = pd.read_csv("docs/walk_forward_predictions.csv")

df["date"] = pd.to_datetime(df["date"])
df["target_date"] = df["date"] + pd.Timedelta(days=1)

# Calculate errors
df["error"] = (
    df["rf_prediction"] - df["actual_discharge"]
)

df["absolute_error"] = df["error"].abs()

df["underprediction_m3s"] = (
    df["actual_discharge"] - df["rf_prediction"]
).clip(lower=0)

# Identify high-flow records
threshold = df["actual_discharge"].quantile(0.90)

high = df[
    df["actual_discharge"] >= threshold
].copy()

# Find worst underpredictions
worst = high.sort_values(
    "underprediction_m3s",
    ascending=False
).head(15)

print("\n1. TOP 15 UNDERPREDICTIONS")
print("----------------------------------------")

print(
    worst[
        [
            "target_date",
            "actual_discharge",
            "rf_prediction",
            "underprediction_m3s"
        ]
    ].round(2).to_string(index=False)
)

# Identify consecutive high-flow events
high = high.sort_values("target_date").reset_index(drop=True)

high["new_event"] = (
    high["target_date"].diff().dt.days.ne(1)
)

high["event_id"] = high["new_event"].cumsum()

events = high.groupby("event_id").agg(
    start_date=("target_date", "min"),
    end_date=("target_date", "max"),
    duration_days=("target_date", "count"),
    peak_actual=("actual_discharge", "max"),
    peak_prediction=("rf_prediction", "max"),
    maximum_underprediction=("underprediction_m3s", "max"),
    mean_absolute_error=("absolute_error", "mean")
).reset_index()

print("\n2. HIGH-FLOW EVENTS")
print("----------------------------------------")

print("Total High-Flow Events:", len(events))

print(
    events.sort_values(
        "peak_actual",
        ascending=False
    ).head(10).round(2).to_string(index=False)
)

# Identify overall peak
peak = df.loc[df["actual_discharge"].idxmax()]

print("\n3. HIGHEST DISCHARGE RECORD")
print("----------------------------------------")

print("Date:", peak["target_date"].date())
print("Actual Discharge:", round(peak["actual_discharge"], 2))
print("AI Prediction:", round(peak["rf_prediction"], 2))
print("Prediction Error:", round(peak["error"], 2))

# Save reports
worst.to_csv(
    "docs/worst_underpredictions.csv",
    index=False
)

events.to_csv(
    "docs/high_flow_events.csv",
    index=False
)

df.sort_values(
    "absolute_error",
    ascending=False
).head(30).to_csv(
    "docs/top_prediction_errors.csv",
    index=False
)

print("\n4. REPORTS SAVED")
print("----------------------------------------")
print("docs/worst_underpredictions.csv")
print("docs/high_flow_events.csv")
print("docs/top_prediction_errors.csv")

print("\n===== PEAK ERROR ANALYSIS COMPLETED =====")
