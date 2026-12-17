import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    confusion_matrix
)

# Load strict validation results
df = pd.read_csv("docs/strict_walk_forward_predictions.csv")
folds = pd.read_csv("docs/strict_walk_forward_metrics.csv")

df["target_date"] = pd.to_datetime(df["target_date"])
df = df.sort_values("target_date")

actual = df["actual_discharge"]
rf = df["rf_prediction"]
baseline = df["baseline_prediction"]

rf_mae = mean_absolute_error(actual, rf)
base_mae = mean_absolute_error(actual, baseline)

rf_rmse = np.sqrt(mean_squared_error(actual, rf))
base_rmse = np.sqrt(mean_squared_error(actual, baseline))

rf_r2 = r2_score(actual, rf)

improvement = (1 - rf_mae / base_mae) * 100

plt.style.use("dark_background")

fig, axes = plt.subplots(2, 2, figsize=(16, 11))

fig.patch.set_facecolor("#0b1220")

for ax in axes.flat:
    ax.set_facecolor("#17243a")
    ax.grid(alpha=0.15)

# Graph 1: Historical predictions
axes[0, 0].plot(
    df["target_date"], actual,
    label="GloFAS Reference", color="#38bdf8"
)

axes[0, 0].plot(
    df["target_date"], rf,
    label="AI Prediction", color="#22c55e",
    alpha=0.8
)

axes[0, 0].set_title("Historical River Discharge Predictions")
axes[0, 0].set_ylabel("Discharge (m3/s)")
axes[0, 0].legend()

# Graph 2: Model performance
x = np.arange(2)

axes[0, 1].bar(
    x - 0.18,
    [rf_mae, rf_rmse],
    width=0.36,
    label="Random Forest",
    color="#22c55e"
)

axes[0, 1].bar(
    x + 0.18,
    [base_mae, base_rmse],
    width=0.36,
    label="Persistence Baseline",
    color="#f59e0b"
)

axes[0, 1].set_xticks(x, ["MAE", "RMSE"])
axes[0, 1].set_ylabel("Error (m3/s)")
axes[0, 1].set_title("Model Performance Comparison")
axes[0, 1].legend()

# Graph 3: Walk-forward validation
axes[1, 0].plot(
    folds["fold"],
    folds["rf_mae"],
    marker="o",
    label="Random Forest",
    color="#22c55e"
)

axes[1, 0].plot(
    folds["fold"],
    folds["baseline_mae"],
    marker="o",
    label="Baseline",
    color="#f59e0b"
)

axes[1, 0].set_title("Five-Fold Walk-Forward Validation")
axes[1, 0].set_xlabel("Validation Fold")
axes[1, 0].set_ylabel("MAE (m3/s)")
axes[1, 0].set_xticks(folds["fold"])
axes[1, 0].legend()

# Graph 4: Highest discharge event
peak_date = df.loc[actual.idxmax(), "target_date"]

event = df[
    (df["target_date"] >= peak_date - pd.Timedelta(days=7)) &
    (df["target_date"] <= peak_date + pd.Timedelta(days=7))
]

axes[1, 1].plot(
    event["target_date"],
    event["actual_discharge"],
    marker="o",
    label="GloFAS Reference",
    color="#38bdf8"
)

axes[1, 1].plot(
    event["target_date"],
    event["rf_prediction"],
    marker="o",
    label="AI Prediction",
    color="#22c55e"
)

axes[1, 1].plot(
    event["target_date"],
    event["baseline_prediction"],
    linestyle="--",
    label="Baseline",
    color="#f59e0b"
)

axes[1, 1].set_title("Extreme Discharge Event Analysis")
axes[1, 1].set_ylabel("Discharge (m3/s)")
axes[1, 1].legend()

for ax in [axes[0, 0], axes[1, 1]]:
    ax.tick_params(axis="x", rotation=25)

fig.suptitle(
    "FLOODWATCH LK | Machine Learning Research Results",
    fontsize=23,
    color="#38bdf8"
)

fig.text(
    0.5, 0.01,
    "Historical modelled discharge data - Research prototype only",
    ha="center",
    color="#fbbf24"
)

plt.tight_layout(rect=[0, 0.04, 1, 0.94])

plt.savefig(
    "docs/final_research_report.png",
    dpi=200,
    facecolor=fig.get_facecolor()
)

plt.close()

# Classification confusion matrix
classes = pd.read_csv(
    "docs/flood_risk_classification_predictions.csv"
)

labels = ["LOW", "MODERATE", "HIGH", "VERY HIGH"]

matrix = confusion_matrix(
    classes["actual_class"],
    classes["predicted_class"],
    labels=[0, 1, 2, 3]
)

fig, ax = plt.subplots(figsize=(8, 7))

im = ax.imshow(matrix, cmap="Blues")

ax.set_xticks(range(4), labels)
ax.set_yticks(range(4), labels)

for i in range(4):
    for j in range(4):
        ax.text(
            j, i, str(matrix[i, j]),
            ha="center",
            va="center",
            color="white" if matrix[i, j] > matrix.max()/2 else "black",
            fontsize=13
        )

ax.set_xlabel("Predicted Category")
ax.set_ylabel("Reference Category")
ax.set_title("Discharge Classification - Validation Experiment")

fig.colorbar(im, ax=ax)

plt.tight_layout()

plt.savefig(
    "docs/final_confusion_matrix.png",
    dpi=200
)

plt.close()

print("=" * 55)
print("FLOODWATCH LK")
print("FINAL RESEARCH REPORTS GENERATED")
print("=" * 55)

print("Test Records:", len(df))
print("Random Forest MAE:", round(rf_mae, 3))
print("Random Forest RMSE:", round(rf_rmse, 3))
print("R2 Score:", round(rf_r2, 4))
print("MAE Improvement:", round(improvement, 2), "%")

print("\nFILES CREATED:")
print("docs/final_research_report.png")
print("docs/final_confusion_matrix.png")

print("\nREPORT GENERATION COMPLETED!")
