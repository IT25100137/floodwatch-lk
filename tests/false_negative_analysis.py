import pandas as pd
import numpy as np

print("=" * 55)
print("FLOODWATCH LK")
print("FALSE NEGATIVE ANALYSIS")
print("=" * 55)

df = pd.read_csv(
    "docs/high_flow_detection_predictions.csv"
)

# Convert saved boolean columns safely
for col in ["actual_high", "rf_high", "baseline_high"]:
    df[col] = (
        df[col].astype(str).str.lower().map(
            {"true": True, "false": False}
        )
    )

if df[["actual_high", "rf_high", "baseline_high"]].isnull().any().any():
    raise ValueError("Invalid classification values detected!")

# Identify missed events
missed = df[
    (df["actual_high"]) &
    (~df["rf_high"])
].copy()

# Calculate missed-event severity
missed["missed_by_m3s"] = (
    missed["actual_discharge"] - missed["threshold"]
)

missed["prediction_gap_m3s"] = (
    missed["threshold"] - missed["rf_prediction"]
)

missed["baseline_also_missed"] = (
    ~missed["baseline_high"]
)

print("\nFALSE NEGATIVE SUMMARY")
print("--------------------------------")

print("Total Records:", len(df))
print("AI Missed Events:", len(missed))
print(
    "Baseline Also Missed:",
    int(missed["baseline_also_missed"].sum())
)
print(
    "AI Only Missed:",
    int((~missed["baseline_also_missed"]).sum())
)

print("\nMISSED EVENT DETAILS")
print("--------------------------------")

columns = [
    "target_date",
    "fold",
    "threshold",
    "actual_discharge",
    "rf_prediction",
    "baseline_prediction",
    "missed_by_m3s",
    "prediction_gap_m3s",
    "baseline_also_missed"
]

print(
    missed[columns]
    .sort_values("actual_discharge", ascending=False)
    .round(2)
    .to_string(index=False)
)

print("\nSEVERITY ANALYSIS")
print("--------------------------------")

if len(missed) > 0:

    print(
        "Average Actual Discharge:",
        round(missed["actual_discharge"].mean(), 2)
    )

    print(
        "Maximum Actual Discharge:",
        round(missed["actual_discharge"].max(), 2)
    )

    print(
        "Average Prediction Gap:",
        round(missed["prediction_gap_m3s"].mean(), 2)
    )

    print(
        "Maximum Prediction Gap:",
        round(missed["prediction_gap_m3s"].max(), 2)
    )

# Save detailed report
missed.to_csv(
    "docs/false_negative_cases.csv",
    index=False
)

summary = pd.DataFrame([{
    "total_records": len(df),
    "ai_false_negatives": len(missed),
    "baseline_also_missed": int(missed["baseline_also_missed"].sum()),
    "ai_only_missed": int((~missed["baseline_also_missed"]).sum()),
    "average_actual_discharge": missed["actual_discharge"].mean(),
    "maximum_actual_discharge": missed["actual_discharge"].max(),
    "average_prediction_gap": missed["prediction_gap_m3s"].mean()
}])

summary.to_csv(
    "docs/false_negative_summary.csv",
    index=False
)

print("\nFILES SAVED")
print("docs/false_negative_cases.csv")
print("docs/false_negative_summary.csv")

print("\n===== FALSE NEGATIVE ANALYSIS COMPLETED =====")
