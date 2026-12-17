import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# Load dataset and trained model
df = pd.read_csv("data/kelani_ml_dataset.csv")

df["date"] = pd.to_datetime(df["date"])
df["target_date"] = pd.to_datetime(df["target_date"])

df = df.sort_values("date").reset_index(drop=True)

saved = joblib.load("models/kelani_discharge_model.joblib")

model = saved["model"]
features = saved["features"]

X = df[features].apply(pd.to_numeric, errors="coerce")

y = df["target_discharge_next_day_m3s"]

# Same chronological split
split_index = int(len(df) * 0.80)

X_test = X.iloc[split_index:]
y_test = y.iloc[split_index:]

# Predictions
rf_predictions = model.predict(X_test)

baseline_predictions = X_test["discharge_m3s"]

# Feature importance
importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    "Importance", ascending=False
)

importance.to_csv(
    "docs/feature_importance.csv",
    index=False
)

# Prediction comparison
results = pd.DataFrame({
    "date": df.iloc[split_index:]["target_date"].values,
    "actual_discharge": y_test.values,
    "random_forest_prediction": rf_predictions,
    "baseline_prediction": baseline_predictions.values
})

results["rf_absolute_error"] = abs(
    results["actual_discharge"]
    - results["random_forest_prediction"]
)

results["baseline_absolute_error"] = abs(
    results["actual_discharge"]
    - results["baseline_prediction"]
)

results.to_csv(
    "docs/test_predictions.csv",
    index=False
)

# High error analysis
high_errors = results.sort_values(
    "rf_absolute_error", ascending=False
).head(10)

print("===== FLOODWATCH LK =====")
print("MODEL ERROR ANALYSIS")
print("----------------------------")

print("\nTOP 10 IMPORTANT FEATURES")

print(importance.head(10).to_string(index=False))

print("\nTOP 10 LARGEST RF PREDICTION ERRORS")

print(
    high_errors[
        [
            "date",
            "actual_discharge",
            "random_forest_prediction",
            "rf_absolute_error"
        ]
    ].to_string(index=False)
)

print("\nOVERALL MODEL COMPARISON")

print(
    "RF MAE:",
    round(mean_absolute_error(y_test, rf_predictions), 3)
)

print(
    "Baseline MAE:",
    round(mean_absolute_error(y_test, baseline_predictions), 3)
)

print(
    "RF RMSE:",
    round(np.sqrt(mean_squared_error(y_test, rf_predictions)), 3)
)

print(
    "Baseline RMSE:",
    round(np.sqrt(mean_squared_error(y_test, baseline_predictions)), 3)
)

print("\nFILES SAVED:")
print("docs/feature_importance.csv")
print("docs/test_predictions.csv")

print("\n===== ANALYSIS COMPLETED =====")
