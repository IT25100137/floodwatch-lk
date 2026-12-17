import pandas as pd
import matplotlib.pyplot as plt

# Load analysis files
importance = pd.read_csv("docs/feature_importance.csv")
results = pd.read_csv("docs/test_predictions.csv")

results["date"] = pd.to_datetime(results["date"])

fig, axes = plt.subplots(3, 1, figsize=(13, 15))

# 1. Feature Importance
top_features = importance.head(10).sort_values("Importance")

axes[0].barh(
    top_features["Feature"],
    top_features["Importance"]
)

axes[0].set_title("Top 10 Machine Learning Features")
axes[0].set_xlabel("Feature Importance")
axes[0].grid(axis="x")

# 2. Actual vs Predicted
axes[1].plot(
    results["date"],
    results["actual_discharge"],
    label="Actual Discharge"
)

axes[1].plot(
    results["date"],
    results["random_forest_prediction"],
    label="Random Forest"
)

axes[1].plot(
    results["date"],
    results["baseline_prediction"],
    label="Baseline",
    alpha=0.7
)

axes[1].set_title("Actual vs Predicted River Discharge")
axes[1].set_ylabel("Discharge (m3/s)")
axes[1].legend()
axes[1].grid(True)

# 3. Prediction Error
axes[2].hist(
    results["rf_absolute_error"],
    bins=30
)

axes[2].set_title("Random Forest Prediction Error")
axes[2].set_xlabel("Absolute Error (m3/s)")
axes[2].set_ylabel("Number of Predictions")
axes[2].grid(True)

plt.tight_layout()

plt.savefig(
    "docs/model_diagnostics.png",
    dpi=150
)

plt.close()

print("================================")
print("FLOODWATCH LK")
print("MODEL VISUALIZATION COMPLETED")
print("================================")
print("Saved: docs/model_diagnostics.png")
