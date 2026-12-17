import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("=" * 55)
print("          FLOODWATCH LK")
print("     WALK-FORWARD VALIDATION")
print("=" * 55)

# Load dataset
df = pd.read_csv("data/kelani_ml_dataset.csv")

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

# Seasonal features
day = df["date"].dt.dayofyear

df["season_sin"] = np.sin(2 * np.pi * day / 365.25)
df["season_cos"] = np.cos(2 * np.pi * day / 365.25)

# Target: change in discharge
y = (
    df["target_discharge_next_day_m3s"]
    - df["discharge_m3s"]
)

# Exclude target and date columns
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

X = df[features].apply(pd.to_numeric, errors="coerce")

# Check data
if X.isnull().any().any() or y.isnull().any():
    raise ValueError("Missing values detected!")

# Five chronological folds
tscv = TimeSeriesSplit(n_splits=5)

all_results = []
fold_results = []

fold_number = 0

for train_idx, test_idx in tscv.split(X):

    fold_number += 1

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]

    current = df["discharge_m3s"].iloc[test_idx]
    actual = df["target_discharge_next_day_m3s"].iloc[test_idx]

    model = RandomForestRegressor(
        n_estimators=400,
        max_depth=10,
        min_samples_leaf=5,
        max_features=0.8,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predicted_change = model.predict(X_test)

    predicted_discharge = current + predicted_change

    baseline = current

    rf_mae = mean_absolute_error(actual, predicted_discharge)
    rf_rmse = np.sqrt(mean_squared_error(actual, predicted_discharge))

    base_mae = mean_absolute_error(actual, baseline)
    base_rmse = np.sqrt(mean_squared_error(actual, baseline))

    print("\nFOLD", fold_number)
    print("-----------------------------")
    print("Training Records:", len(train_idx))
    print("Testing Records:", len(test_idx))
    print("Test Start:", df.iloc[test_idx[0]]["date"].date())
    print("Test End:", df.iloc[test_idx[-1]]["target_date"])
    print("RF MAE:", round(rf_mae, 3))
    print("Baseline MAE:", round(base_mae, 3))
    print("RF RMSE:", round(rf_rmse, 3))
    print("Baseline RMSE:", round(base_rmse, 3))

    fold_results.append({
        "fold": fold_number,
        "training_records": len(train_idx),
        "testing_records": len(test_idx),
        "rf_mae": rf_mae,
        "baseline_mae": base_mae,
        "rf_rmse": rf_rmse,
        "baseline_rmse": base_rmse
    })

    all_results.append(pd.DataFrame({
        "date": df["date"].iloc[test_idx].values,
        "actual_discharge": actual.values,
        "rf_prediction": predicted_discharge,
        "baseline_prediction": baseline
    }))

# Combine all out-of-fold predictions
results = pd.concat(all_results, ignore_index=True)

# Overall metrics
rf_mae = mean_absolute_error(
    results["actual_discharge"],
    results["rf_prediction"]
)

rf_rmse = np.sqrt(mean_squared_error(
    results["actual_discharge"],
    results["rf_prediction"]
))

rf_r2 = r2_score(
    results["actual_discharge"],
    results["rf_prediction"]
)

base_mae = mean_absolute_error(
    results["actual_discharge"],
    results["baseline_prediction"]
)

base_rmse = np.sqrt(mean_squared_error(
    results["actual_discharge"],
    results["baseline_prediction"]
))

base_r2 = r2_score(
    results["actual_discharge"],
    results["baseline_prediction"]
)

print("\n" + "=" * 55)
print("OVERALL WALK-FORWARD RESULTS")
print("=" * 55)

print("\nRANDOM FOREST")
print("MAE:", round(rf_mae, 3))
print("RMSE:", round(rf_rmse, 3))
print("R2:", round(rf_r2, 4))

print("\nPERSISTENCE BASELINE")
print("MAE:", round(base_mae, 3))
print("RMSE:", round(base_rmse, 3))
print("R2:", round(base_r2, 4))

print("\nMODEL COMPARISON")

if rf_mae < base_mae and rf_rmse < base_rmse:
    print("Random Forest wins on both MAE and RMSE.")
else:
    print("Random Forest does not win on both metrics.")

# Save reports
pd.DataFrame(fold_results).to_csv(
    "docs/walk_forward_fold_metrics.csv",
    index=False
)

results.to_csv(
    "docs/walk_forward_predictions.csv",
    index=False
)

pd.DataFrame([
    {"model": "Random Forest", "MAE": rf_mae, "RMSE": rf_rmse, "R2": rf_r2},
    {"model": "Persistence Baseline", "MAE": base_mae, "RMSE": base_rmse, "R2": base_r2}
]).to_csv(
    "docs/walk_forward_final_metrics.csv",
    index=False
)

print("\nREPORTS SAVED:")
print("docs/walk_forward_fold_metrics.csv")
print("docs/walk_forward_predictions.csv")
print("docs/walk_forward_final_metrics.csv")

print("\n===== WALK-FORWARD VALIDATION COMPLETED =====")
