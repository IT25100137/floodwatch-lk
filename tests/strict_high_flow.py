import pandas as pd
import numpy as np

print("=" * 55)
print("FLOODWATCH LK")
print("STRICT HIGH-FLOW VALIDATION")
print("=" * 55)

df = pd.read_csv("docs/strict_walk_forward_predictions.csv")

actual = df["actual_discharge"]
rf = df["rf_prediction"]
baseline = df["baseline_prediction"]

# Top 10% high discharge group
threshold = actual.quantile(0.90)

high = df[actual >= threshold].copy()

a = high["actual_discharge"]
p = high["rf_prediction"]
b = high["baseline_prediction"]

# Metrics
rf_mae = np.mean(np.abs(a - p))
rf_rmse = np.sqrt(np.mean((a - p) ** 2))

base_mae = np.mean(np.abs(a - b))
base_rmse = np.sqrt(np.mean((a - b) ** 2))

bias = np.mean(p - a)
underprediction = np.mean(p < a) * 100

print("\nHIGH-FLOW GROUP")
print("--------------------------------")

print("Threshold:", round(threshold, 2), "m3/s")
print("Records:", len(high))

print("\nRANDOM FOREST")
print("--------------------------------")

print("MAE:", round(rf_mae, 3))
print("RMSE:", round(rf_rmse, 3))
print("Bias:", round(bias, 3))
print("Underprediction:", round(underprediction, 2), "%")

print("\nBASELINE")
print("--------------------------------")

print("MAE:", round(base_mae, 3))
print("RMSE:", round(base_rmse, 3))

# Peak event
peak = df.loc[actual.idxmax()]

print("\nHIGHEST DISCHARGE")
print("--------------------------------")

print("Date:", peak["target_date"])
print("Actual:", round(peak["actual_discharge"], 2))
print("RF Prediction:", round(peak["rf_prediction"], 2))
print("Baseline:", round(peak["baseline_prediction"], 2))

print("\nCOMPARISON")

if rf_mae < base_mae:
    print("RF wins on High-Flow MAE")
else:
    print("Baseline wins on High-Flow MAE")

if rf_rmse < base_rmse:
    print("RF wins on High-Flow RMSE")
else:
    print("Baseline wins on High-Flow RMSE")

# Save report
pd.DataFrame([{
    "threshold": threshold,
    "records": len(high),
    "rf_mae": rf_mae,
    "rf_rmse": rf_rmse,
    "rf_bias": bias,
    "underprediction_pct": underprediction,
    "baseline_mae": base_mae,
    "baseline_rmse": base_rmse
}]).to_csv(
    "docs/strict_high_flow_metrics.csv",
    index=False
)

high.to_csv(
    "docs/strict_high_flow_predictions.csv",
    index=False
)

print("\nFILES SAVED")
print("docs/strict_high_flow_metrics.csv")
print("docs/strict_high_flow_predictions.csv")

print("\n===== STRICT HIGH-FLOW VALIDATION COMPLETED =====")
