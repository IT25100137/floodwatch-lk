import pandas as pd
import numpy as np

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# Load predictions
old = pd.read_csv("docs/test_predictions.csv")
new = pd.read_csv("docs/improved_predictions.csv")

actual = old["actual_discharge"]

models = {
    "Original Random Forest": old["random_forest_prediction"],
    "Improved Random Forest": new["predicted_discharge"],
    "Persistence Baseline": old["baseline_prediction"]
}

results = []

for name, prediction in models.items():

    mae = mean_absolute_error(actual, prediction)

    rmse = np.sqrt(
        mean_squared_error(actual, prediction)
    )

    r2 = r2_score(actual, prediction)

    results.append({
        "Model": name,
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "R2": round(r2, 4)
    })

comparison = pd.DataFrame(results)

comparison.to_csv(
    "docs/final_model_comparison.csv",
    index=False
)

print("===== FLOODWATCH LK =====")
print("FINAL MODEL COMPARISON")
print("----------------------------")

print(comparison.to_string(index=False))

best_model = comparison.loc[
    comparison["MAE"].idxmin(), "Model"
]

print("\nBest Model by MAE:", best_model)

print("\nSaved:")
print("docs/final_model_comparison.csv")

print("\n===== COMPARISON COMPLETED =====")
