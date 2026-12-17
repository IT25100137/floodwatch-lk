import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    balanced_accuracy_score,
    f1_score
)

print("=" * 60)
print("FLOODWATCH LK")
print("FLOOD RISK CLASSIFICATION")
print("=" * 60)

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

y = df["target_discharge_next_day_m3s"]

if X.isnull().any().any() or y.isnull().any():
    raise ValueError("Missing values detected!")

risk_names = [
    "LOW",
    "MODERATE",
    "HIGH",
    "VERY HIGH"
]

def assign_risk(values, thresholds):
    return np.digitize(
        np.asarray(values),
        thresholds,
        right=True
    )

tscv = TimeSeriesSplit(
    n_splits=5,
    gap=1
)

all_predictions = []
fold_reports = []

for fold, (train_idx, test_idx) in enumerate(
    tscv.split(X), 1
):

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    # Training-only thresholds
    thresholds = np.quantile(
        y_train,
        [0.50, 0.75, 0.90]
    )

    if len(np.unique(thresholds)) != 3:
        raise ValueError(
            "Duplicate risk thresholds detected."
        )

    train_classes = assign_risk(
        y_train,
        thresholds
    )

    actual_classes = assign_risk(
        y_test,
        thresholds
    )

    model = RandomForestClassifier(
        n_estimators=400,
        max_depth=10,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )

    model.fit(
        X_train,
        train_classes
    )

    predicted_classes = model.predict(X_test)

    # Persistence baseline
    baseline_classes = assign_risk(
        X_test["discharge_m3s"],
        thresholds
    )

    rf_accuracy = accuracy_score(
        actual_classes,
        predicted_classes
    )

    rf_balanced = balanced_accuracy_score(
        actual_classes,
        predicted_classes
    )

    rf_f1 = f1_score(
        actual_classes,
        predicted_classes,
        average="macro",
        zero_division=0
    )

    base_accuracy = accuracy_score(
        actual_classes,
        baseline_classes
    )

    base_f1 = f1_score(
        actual_classes,
        baseline_classes,
        average="macro",
        zero_division=0
    )

    print("\nFOLD:", fold)
    print("-" * 45)

    print("Training Records:", len(train_idx))
    print("Testing Records:", len(test_idx))

    print("LOW Threshold:", round(thresholds[0], 2))
    print("MODERATE Threshold:", round(thresholds[1], 2))
    print("HIGH Threshold:", round(thresholds[2], 2))

    print("\nRandom Forest")
    print("Accuracy:", round(rf_accuracy, 4))
    print("Balanced Accuracy:", round(rf_balanced, 4))
    print("Macro F1:", round(rf_f1, 4))

    print("\nPersistence Baseline")
    print("Accuracy:", round(base_accuracy, 4))
    print("Macro F1:", round(base_f1, 4))

    print("\nClassification Report")

    print(
        classification_report(
            actual_classes,
            predicted_classes,
            labels=[0, 1, 2, 3],
            target_names=risk_names,
            zero_division=0
        )
    )

    fold_reports.append({
        "fold": fold,
        "low_threshold": thresholds[0],
        "moderate_threshold": thresholds[1],
        "high_threshold": thresholds[2],
        "rf_accuracy": rf_accuracy,
        "rf_balanced_accuracy": rf_balanced,
        "rf_macro_f1": rf_f1,
        "baseline_accuracy": base_accuracy,
        "baseline_macro_f1": base_f1
    })

    all_predictions.append(
        pd.DataFrame({
            "date": df["date"].iloc[test_idx].values,
            "target_date": df["target_date"].iloc[test_idx].values,
            "actual_discharge": y_test.values,
            "predicted_class": predicted_classes,
            "actual_class": actual_classes,
            "baseline_class": baseline_classes,
            "low_threshold": thresholds[0],
            "moderate_threshold": thresholds[1],
            "high_threshold": thresholds[2],
            "fold": fold
        })
    )

# Combine results
results = pd.concat(
    all_predictions,
    ignore_index=True
)

actual = results["actual_class"]
predicted = results["predicted_class"]
baseline = results["baseline_class"]

print("\n" + "=" * 60)
print("OVERALL RISK CLASSIFICATION")
print("=" * 60)

print("\nRandom Forest")
print(
    "Accuracy:",
    round(accuracy_score(actual, predicted), 4)
)

print(
    "Balanced Accuracy:",
    round(balanced_accuracy_score(actual, predicted), 4)
)

print(
    "Macro F1:",
    round(f1_score(
        actual,
        predicted,
        average="macro",
        zero_division=0
    ), 4)
)

print("\nPersistence Baseline")
print(
    "Accuracy:",
    round(accuracy_score(actual, baseline), 4)
)

print(
    "Macro F1:",
    round(f1_score(
        actual,
        baseline,
        average="macro",
        zero_division=0
    ), 4)
)

print("\nCONFUSION MATRIX")

print(
    confusion_matrix(
        actual,
        predicted,
        labels=[0, 1, 2, 3]
    )
)

# Save results
results.to_csv(
    "docs/flood_risk_classification_predictions.csv",
    index=False
)

pd.DataFrame(fold_reports).to_csv(
    "docs/flood_risk_classification_metrics.csv",
    index=False
)

print("\nFILES SAVED")

print(
    "docs/flood_risk_classification_predictions.csv"
)

print(
    "docs/flood_risk_classification_metrics.csv"
)

print("\n===== FLOOD RISK CLASSIFICATION COMPLETED =====")
