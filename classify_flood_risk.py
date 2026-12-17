import pandas as pd
import numpy as np

from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score

# Load datasets
df = pd.read_csv("data/kelani_ml_dataset.csv")
old = pd.read_csv("docs/test_predictions.csv")
new = pd.read_csv("docs/improved_predictions.csv")

# Chronological training boundary
split = int(len(df) * 0.80)

# Calculate thresholds using training data only
train_discharge = df[
    "target_discharge_next_day_m3s"
].iloc[:split]

low_limit = train_discharge.quantile(0.75)
moderate_limit = train_discharge.quantile(0.90)
high_limit = train_discharge.quantile(0.97)

labels = ["LOW", "MODERATE", "HIGH", "SEVERE"]

def classify(values):

    values = np.asarray(values)

    return np.select(
        [
            values <= low_limit,
            values <= moderate_limit,
            values <= high_limit
        ],
        labels[:3],
        default="SEVERE"
    )

# Classify actual and predicted discharge
actual = old["actual_discharge"]

rf_prediction = new["predicted_discharge"]

baseline = old["baseline_prediction"]

actual_risk = classify(actual)
rf_risk = classify(rf_prediction)
baseline_risk = classify(baseline)

# Create result dataset
results = pd.DataFrame({
    "date": old["date"],
    "actual_discharge": actual,
    "predicted_discharge": rf_prediction,
    "actual_level": actual_risk,
    "predicted_level": rf_risk,
    "baseline_level": baseline_risk
})

# Save results
results.to_csv(
    "docs/flood_risk_results.csv",
    index=False
)

# Classification evaluation
print("===== FLOODWATCH LK =====")
print("FLOOD RISK CLASSIFICATION")
print("==============================")

print("\nPROVISIONAL DISCHARGE THRESHOLDS")

print("LOW: Up to", round(low_limit, 2))
print("MODERATE: Up to", round(moderate_limit, 2))
print("HIGH: Up to", round(high_limit, 2))
print("SEVERE: Above", round(high_limit, 2))

print("\nACTUAL RISK DISTRIBUTION")

print(
    pd.Series(actual_risk)
    .value_counts()
    .reindex(labels, fill_value=0)
)

print("\nPREDICTED RISK DISTRIBUTION")

print(
    pd.Series(rf_risk)
    .value_counts()
    .reindex(labels, fill_value=0)
)

print("\nIMPROVED MODEL CLASSIFICATION ACCURACY")

print(
    round(
        accuracy_score(actual_risk, rf_risk), 4
    )
)

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        actual_risk,
        rf_risk,
        labels=labels,
        zero_division=0
    )
)

print("\nCONFUSION MATRIX")

print(
    confusion_matrix(
        actual_risk,
        rf_risk,
        labels=labels
    )
)

print("\nSAVED:")
print("docs/flood_risk_results.csv")

print("\n===== CLASSIFICATION COMPLETED =====")
