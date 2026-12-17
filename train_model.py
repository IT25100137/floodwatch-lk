import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv("data/kelani_ml_dataset.csv")

df["date"] = pd.to_datetime(df["date"])
df["target_date"] = pd.to_datetime(df["target_date"])

df = df.sort_values("date").reset_index(drop=True)

# Select input features
excluded = [
    "date",
    "target_date",
    "target_discharge_next_day_m3s"
]

feature_columns = [
    col for col in df.columns
    if col not in excluded
]

X = df[feature_columns].apply(
    pd.to_numeric, errors="coerce"
)

y = pd.to_numeric(
    df["target_discharge_next_day_m3s"],
    errors="coerce"
)

# Check data
if X.isnull().any().any() or y.isnull().any():
    raise ValueError("Missing values found in ML dataset!")

if not np.isfinite(X.to_numpy()).all():
    raise ValueError("Invalid input values found!")

if not np.isfinite(y.to_numpy()).all():
    raise ValueError("Invalid target values found!")

# Chronological 80/20 split
split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# Train Random Forest
model = RandomForestRegressor(
    n_estimators=300,
    max_depth=12,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Baseline: next-day discharge equals current discharge
baseline_predictions = X_test["discharge_m3s"]

# Evaluate model
mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

r2 = r2_score(y_test, predictions)

baseline_mae = mean_absolute_error(
    y_test, baseline_predictions
)

baseline_rmse = np.sqrt(
    mean_squared_error(y_test, baseline_predictions)
)

# Save model and feature information
joblib.dump(
    {
        "model": model,
        "features": feature_columns
    },
    "models/kelani_discharge_model.joblib"
)

# Save evaluation results
metrics = pd.DataFrame({
    "Metric": ["MAE", "RMSE", "R2"],
    "Random_Forest": [mae, rmse, r2],
    "Persistence_Baseline": [
        baseline_mae,
        baseline_rmse,
        r2_score(y_test, baseline_predictions)
    ]
})

metrics.to_csv("docs/model_metrics.csv", index=False)

# Display results
print("===== FLOODWATCH LK =====")
print("RANDOM FOREST MODEL")
print("--------------------------")

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

print("\nMODEL PERFORMANCE")

print("MAE:", round(mae, 3), "m3/s")
print("RMSE:", round(rmse, 3), "m3/s")
print("R2 Score:", round(r2, 4))

print("\nBASELINE PERFORMANCE")

print("Baseline MAE:", round(baseline_mae, 3))
print("Baseline RMSE:", round(baseline_rmse, 3))

print("\nMODEL COMPARISON")

if mae < baseline_mae:
    print("Random Forest has lower MAE than baseline.")
else:
    print("Baseline has equal or lower MAE.")

print("\nTest Period:")
print(df.iloc[split_index]["date"].date(),
      "to", df.iloc[-1]["target_date"])

print("\nModel Saved:")
print("models/kelani_discharge_model.joblib")

print("Metrics Saved:")
print("docs/model_metrics.csv")

print("\n===== TRAINING COMPLETED =====")
