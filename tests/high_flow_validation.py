import pandas as pd
import numpy as np

print("=" * 50)
print("FLOODWATCH LK")
print("HIGH DISCHARGE VALIDATION")
print("=" * 50)

df = pd.read_csv("docs/walk_forward_predictions.csv")

actual = df["actual_discharge"]
rf = df["rf_prediction"]
baseline = df["baseline_prediction"]

# Define top 10% high-discharge observations
threshold = actual.quantile(0.90)

high = df[actual >= threshold].copy()

high_actual = high["actual_discharge"]
high_rf = high["rf_prediction"]
high_baseline = high["baseline_prediction"]

# Calculate metrics
rf_mae = np.mean(np.abs(high_actual - high_rf))
rf_rmse = np.sqrt(np.mean((high_actual - high_rf) ** 2))

base_mae = np.mean(np.abs(high_actual - high_baseline))
base_rmse = np.sqrt(np.mean((high_actual - high_baseline) ** 2))

# Prediction bias
rf_bias = np.mean(high_rf - high_actual)

# Underprediction percentage
underprediction = np.mean(high_rf < high_actual) * 100

print("\nHIGH DISCHARGE GROUP")
print("------------------------------")

print("Statistical Threshold:", round(threshold, 2), "m3/s")
print("Number of Records:", len(high))

print("\nRANDOM FOREST")
print("MAE:", round(rf_mae, 3))
print("RMSE:", round(rf_rmse, 3))
print("Average Bias:", round(rf_bias, 3))
print("Underprediction:", round(underprediction, 2), "%")

print("\nPERSISTENCE BASELINE")
print("MAE:", round(base_mae, 3))
print("RMSE:", round(base_rmse, 3))

print("\nHIGH DISCHARGE COMPARISON")

if rf_mae < base_mae:
    print("Random Forest wins on High-Flow MAE")
else:
    print("Baseline wins on High-Flow MAE")

if rf_rmse < base_rmse:
    print("Random Forest wins on High-Flow RMSE")
else:
    print("Baseline wins on High-Flow RMSE")

# Save report
report = pd.DataFrame([{
    "high_flow_threshold": threshold,
    "records": len(high),
    "rf_mae": rf_mae,
    "rf_rmse": rf_rmse,
    "rf_bias": rf_bias,
    "rf_underprediction_pct": underprediction,
    "baseline_mae": base_mae,
    "baseline_rmse": base_rmse
}])

report.to_csv(
    "docs/high_flow_validation.csv",
    index=False
)

high.to_csv(
    "docs/high_flow_predictions.csv",
    index=False
)

print("\nFILES SAVED")
print("docs/high_flow_validation.csv")
print("docs/high_flow_predictions.csv")

print("\n===== HIGH DISCHARGE ANALYSIS COMPLETED =====")
