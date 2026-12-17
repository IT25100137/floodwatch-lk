import pandas as pd
import numpy as np

print("=" * 55)
print("FLOODWATCH LK")
print("AI VS BASELINE DETECTION COMPARISON")
print("=" * 55)

df = pd.read_csv(
    "docs/high_flow_detection_predictions.csv"
)

def calculate_metrics(actual, predicted):

    tp = int((actual & predicted).sum())
    fp = int((~actual & predicted).sum())
    fn = int((actual & ~predicted).sum())
    tn = int((~actual & ~predicted).sum())

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    miss_rate = fn / (tp + fn) if tp + fn else 0

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Miss_Rate": miss_rate
    }

actual = df["actual_high"].astype(bool)

rf_pred = df["rf_high"].astype(bool)

baseline_pred = df["baseline_high"].astype(bool)

rf = calculate_metrics(actual, rf_pred)

baseline = calculate_metrics(actual, baseline_pred)

print("\nRANDOM FOREST")
print("--------------------------------")

for key, value in rf.items():
    print(key, ":", round(value, 4) if isinstance(value, float) else value)

print("\nPERSISTENCE BASELINE")
print("--------------------------------")

for key, value in baseline.items():
    print(key, ":", round(value, 4) if isinstance(value, float) else value)

print("\nCOMPARISON")
print("--------------------------------")

print(
    "RF Recall Improvement:",
    round((rf["Recall"] - baseline["Recall"]) * 100, 2),
    "percentage points"
)

print(
    "RF Miss Rate:",
    round(rf["Miss_Rate"] * 100, 2), "%"
)

print(
    "Baseline Miss Rate:",
    round(baseline["Miss_Rate"] * 100, 2), "%"
)

comparison = pd.DataFrame([
    {"Model": "Random Forest", **rf},
    {"Model": "Persistence Baseline", **baseline}
])

comparison.to_csv(
    "docs/detection_model_comparison.csv",
    index=False
)

print("\nSaved:")
print("docs/detection_model_comparison.csv")

print("\n===== DETECTION COMPARISON COMPLETED =====")
