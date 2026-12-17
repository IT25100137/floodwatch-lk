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

df = df.sort_values("date").reset_index(drop=True)

# Add seasonal features
day_of_year = df["date"].dt.dayofyear

df["season_sin"] = np.sin(
    2 * np.pi * day_of_year / 365.25
)

df["season_cos"] = np.cos(
    2 * np.pi * day_of_year / 365.25
)

# Create change target
df["discharge_change"] = (
    df["target_discharge_next_day_m3s"]
    - df["discharge_m3s"]
)

# Select features
excluded = [
    "date",
    "target_date",
    "target_discharge_next_day_m3s",
    "discharge_change"
]

features = [
    col for col in df.columns
    if col not in excluded
]

X = df[features].apply(
    pd.to_numeric, errors="coerce"
)

y = df["discharge_change"]

# Chronological split
split = int(len(df) * 0.80)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

# Train model
model = RandomForestRegressor(
    n_estimators=400,
    max_depth=10,
    min_samples_leaf=5,
    max_features=0.8,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Predict discharge change
predicted_change = model.predict(X_test)

# Convert change into discharge prediction
current_discharge = X_test["discharge_m3s"]

predicted_discharge = (
    current_discharge + predicted_change
)

actual_discharge = (
    df["target_discharge_next_day_m3s"].iloc[split:]
)

# Baseline prediction
baseline = current_discharge

# Evaluation
rf_mae = mean_absolute_error(
    actual_discharge, predicted_discharge
)

rf_rmse = np.sqrt(
    mean_squared_error(
        actual_discharge, predicted_discharge
    )
)

rf_r2 = r2_score(
    actual_discharge, predicted_discharge
)

base_mae = mean_absolute_error(
    actual_discharge, baseline
)

base_rmse = np.sqrt(
    mean_squared_error(actual_discharge, baseline)
)

base_r2 = r2_score(actual_discharge, baseline)

# Save model
joblib.dump(
    {
        "model": model,
        "features": features
    },
    "models/kelani_change_model.joblib"
)

# Save predictions
results = pd.DataFrame({
    "actual_discharge": actual_discharge.values,
    "predicted_discharge": predicted_discharge.values,
    "baseline_discharge": baseline.values
})

results.to_csv(
    "docs/improved_predictions.csv",
    index=False
)

# Display results
print("===== FLOODWATCH LK =====")
print("IMPROVED RANDOM FOREST MODEL")
print("------------------------------")

print("\nRANDOM FOREST RESULTS")
print("MAE:", round(rf_mae, 3))
print("RMSE:", round(rf_rmse, 3))
print("R2:", round(rf_r2, 4))

print("\nBASELINE RESULTS")
print("MAE:", round(base_mae, 3))
print("RMSE:", round(base_rmse, 3))
print("R2:", round(base_r2, 4))

print("\nMODEL COMPARISON")

if rf_mae < base_mae:
    print("RF wins on MAE")
else:
    print("Baseline wins on MAE")

if rf_rmse < base_rmse:
    print("RF wins on RMSE")
else:
    print("Baseline wins on RMSE")

print("\nSaved:")
print("models/kelani_change_model.joblib")
print("docs/improved_predictions.csv")

print("\n===== IMPROVED MODEL COMPLETED =====")
