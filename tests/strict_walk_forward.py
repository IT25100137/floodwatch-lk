import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("=" * 55)
print("FLOODWATCH LK")
print("STRICT WALK-FORWARD VALIDATION")
print("=" * 55)

df = pd.read_csv("data/kelani_ml_dataset.csv")

df["date"] = pd.to_datetime(df["date"])
df["target_date"] = pd.to_datetime(df["target_date"])

df = df.sort_values("date").reset_index(drop=True)

# Seasonal features
day = df["date"].dt.day_of_year

df["season_sin"] = np.sin(2 * np.pi * day / 365.25)
df["season_cos"] = np.cos(2 * np.pi * day / 365.25)

# Target
y = (
    df["target_discharge_next_day_m3s"]
    - df["discharge_m3s"]
)

# Input features
excluded = [
    "date",
    "target_date",
    "target_discharge_next_day_m3s"
]

features = [
    col for col in df.columns
    if col not in excluded
]

X = df[features].apply(pd.to_numeric, errors="coerce")

if X.isnull().any().any() or y.isnull().any():
    raise ValueError("Missing values detected!")

# Strict chronological validation
tscv = TimeSeriesSplit(n_splits=5, gap=1)

predictions = []
fold_metrics = []

for fold, (train_idx, test_idx) in enumerate(tscv.split(X), 1):

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]

    train_target_end = df.iloc[train_idx[-1]]["target_date"]
    test_input_start = df.iloc[test_idx[0]]["date"]

    if train_target_end >= test_input_start:
        raise ValueError("Training/testing date overlap detected!")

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

    current = X_test["discharge_m3s"]

    predicted = current + predicted_change

    actual = df["target_discharge_next_day_m3s"].iloc[test_idx]

    baseline = current

    rf_mae = mean_absolute_error(actual, predicted)
    rf_rmse = np.sqrt(mean_squared_error(actual, predicted))

    base_mae = mean_absolute_error(actual, baseline)
    base_rmse = np.sqrt(mean_squared_error(actual, baseline))

    print("\nFOLD:", fold)
    print("Training:", len(train_idx))
    print("Testing:", len(test_idx))
    print("Training Target End:", train_target_end.date())
    print("Testing Input Start:", test_input_start.date())
    print("RF MAE:", round(rf_mae, 3))
    print("Baseline MAE:", round(base_mae, 3))
    print("RF RMSE:", round(rf_rmse, 3))
    print("Baseline RMSE:", round(base_rmse, 3))

    fold_metrics.append({
        "fold": fold,
        "rf_mae": rf_mae,
        "baseline_mae": base_mae,
        "rf_rmse": rf_rmse,
        "baseline_rmse": base_rmse
    })

    predictions.append(pd.DataFrame({
        "date": df["date"].iloc[test_idx].values,
        "target_date": df["target_date"].iloc[test_idx].values,
        "actual_discharge": actual.values,
        "rf_prediction": predicted,
        "baseline_prediction": baseline.values
    }))

results = pd.concat(predictions, ignore_index=True)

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
print("STRICT VALIDATION SUMMARY")
print("=" * 55)

print("RF MAE:", round(rf_mae, 3))
print("Baseline MAE:", round(base_mae, 3))
print("RF RMSE:", round(rf_rmse, 3))
print("Baseline RMSE:", round(base_rmse, 3))
print("RF R2:", round(rf_r2, 4))
print("Baseline R2:", round(base_r2, 4))

results.to_csv(
    "docs/strict_walk_forward_predictions.csv",
    index=False
)

pd.DataFrame(fold_metrics).to_csv(
    "docs/strict_walk_forward_metrics.csv",
    index=False
)

print("\nFILES SAVED")
print("docs/strict_walk_forward_predictions.csv")
print("docs/strict_walk_forward_metrics.csv")

print("\n===== STRICT VALIDATION COMPLETED =====")
