import os
import json
import joblib
import pandas as pd
import numpy as np

from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier
)

print("=" * 60)
print("FLOODWATCH LK")
print("FINAL AI MODEL TRAINING")
print("=" * 60)

os.makedirs("models", exist_ok=True)
os.makedirs("docs", exist_ok=True)

# Load dataset
df = pd.read_csv("data/kelani_ml_dataset.csv")

df["date"] = pd.to_datetime(df["date"])
df["target_date"] = pd.to_datetime(df["target_date"])

df = df.sort_values("date").reset_index(drop=True)

# Seasonal features
day = df["date"].dt.dayofyear

df["season_sin"] = np.sin(
    2 * np.pi * day / 365.25
)

df["season_cos"] = np.cos(
    2 * np.pi * day / 365.25
)

# Regression target: discharge change
y_reg = (
    df["target_discharge_next_day_m3s"]
    - df["discharge_m3s"]
)

# Classification target
y_discharge = df["target_discharge_next_day_m3s"]

# Risk thresholds from complete historical dataset
thresholds = np.quantile(
    y_discharge,
    [0.50, 0.75, 0.90]
)

if len(np.unique(thresholds)) != 3:
    raise ValueError("Risk thresholds are not unique!")

y_class = np.digitize(
    y_discharge,
    thresholds,
    right=True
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

X = df[features].apply(
    pd.to_numeric,
    errors="coerce"
)

if X.isnull().any().any():
    raise ValueError("Missing feature values detected!")

if y_reg.isnull().any() or y_class is None:
    raise ValueError("Invalid target values!")

print("\nDATA INFORMATION")
print("--------------------------------")

print("Records:", len(df))
print("Features:", len(features))
print("Start:", df["date"].min().date())
print("End:", df["target_date"].max().date())

# Train final regression model
print("\n1. TRAINING REGRESSION MODEL")

reg_model = RandomForestRegressor(
    n_estimators=400,
    max_depth=10,
    min_samples_leaf=5,
    max_features=0.8,
    random_state=42,
    n_jobs=-1
)

reg_model.fit(X, y_reg)

reg_bundle = {
    "model": reg_model,
    "features": features,
    "target": "next_day_discharge_change",
    "training_records": len(df)
}

joblib.dump(
    reg_bundle,
    "models/floodwatch_final_regression.joblib"
)

print("Regression Model Saved Successfully!")

# Train final classification model
print("\n2. TRAINING CLASSIFICATION MODEL")

class_model = RandomForestClassifier(
    n_estimators=400,
    max_depth=10,
    min_samples_leaf=5,
    max_features=0.8,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

class_model.fit(X, y_class)

class_bundle = {
    "model": class_model,
    "features": features,
    "thresholds": thresholds.tolist(),
    "risk_labels": [
        "LOW",
        "MODERATE",
        "HIGH",
        "VERY HIGH"
    ],
    "training_records": len(df)
}

joblib.dump(
    class_bundle,
    "models/floodwatch_final_classifier.joblib"
)

print("Classification Model Saved Successfully!")

# Feature importance
importance = pd.DataFrame({
    "feature": features,
    "regression_importance": reg_model.feature_importances_,
    "classification_importance": class_model.feature_importances_
})

importance = importance.sort_values(
    "regression_importance",
    ascending=False
)

importance.to_csv(
    "docs/final_feature_importance.csv",
    index=False
)

# Save risk thresholds
pd.DataFrame({
    "risk_category": [
        "LOW",
        "MODERATE",
        "HIGH",
        "VERY HIGH"
    ],
    "lower_threshold_m3s": [
        None,
        thresholds[0],
        thresholds[1],
        thresholds[2]
    ],
    "upper_threshold_m3s": [
        thresholds[0],
        thresholds[1],
        thresholds[2],
        None
    ]
}).to_csv(
    "docs/final_risk_thresholds.csv",
    index=False
)

# Save metadata
metadata = {
    "project": "FloodWatch LK",
    "model_type": "Random Forest",
    "training_records": len(df),
    "feature_count": len(features),
    "input_start": str(df["date"].min().date()),
    "input_end": str(df["date"].max().date()),
    "risk_thresholds_m3s": thresholds.tolist(),
    "risk_categories": [
        "LOW",
        "MODERATE",
        "HIGH",
        "VERY HIGH"
    ],
    "data_type": "Historical research dataset",
    "warning": "Research prototype only. Not an official flood warning system."
}

with open(
    "docs/final_model_metadata.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metadata, f, indent=4)

print("\nFINAL MODEL SUMMARY")
print("--------------------------------")

print("Training Records:", len(df))
print("Features:", len(features))

print("LOW Threshold:", round(thresholds[0], 2))
print("MODERATE Threshold:", round(thresholds[1], 2))
print("HIGH Threshold:", round(thresholds[2], 2))

print("\nTOP 10 IMPORTANT FEATURES")

print(
    importance.head(10).to_string(index=False)
)

print("\nFILES SAVED")
print("--------------------------------")

print("models/floodwatch_final_regression.joblib")
print("models/floodwatch_final_classifier.joblib")
print("docs/final_feature_importance.csv")
print("docs/final_risk_thresholds.csv")
print("docs/final_model_metadata.json")

print("\n===== FINAL MODEL TRAINING COMPLETED =====")
