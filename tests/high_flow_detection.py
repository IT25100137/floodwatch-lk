import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit

print("=" * 55)
print("FLOODWATCH LK")
print("HIGH-FLOW DETECTION EVALUATION")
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

excluded = [
    "date",
    "target_date",
    "target_discharge_next_day_m3s"
]

features = [
    c for c in df.columns
    if c not in excluded
]

X = df[features].apply(pd.to_numeric, errors="coerce")

if X.isnull().any().any() or y.isnull().any():
    raise ValueError("Missing data detected!")

tscv = TimeSeriesSplit(n_splits=5, gap=1)

all_predictions = []
fold_reports = []

total_tp = 0
total_fp = 0
total_fn = 0

for fold, (train_idx, test_idx) in enumerate(tscv.split(X), 1):

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]

    train = df.iloc[train_idx]
    test = df.iloc[test_idx]

    # Threshold from training data only
    threshold = train[
        "target_discharge_next_day_m3s"
    ].quantile(0.90)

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

    rf_prediction = current + predicted_change

    actual = test["target_discharge_next_day_m3s"]

    baseline = current

    # High-flow classification
    actual_high = actual >= threshold
    rf_high = rf_prediction >= threshold
    baseline_high = baseline >= threshold

    tp = int((actual_high & rf_high).sum())
    fp = int((~actual_high & rf_high).sum())
    fn = int((actual_high & ~rf_high).sum())

    b_tp = int((actual_high & baseline_high).sum())
    b_fp = int((~actual_high & baseline_high).sum())
    b_fn = int((actual_high & ~baseline_high).sum())

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    baseline_recall = (
        b_tp / (b_tp + b_fn)
        if b_tp + b_fn else 0
    )

    miss_rate = (
        fn / (tp + fn)
        if tp + fn else 0
    )

    total_tp += tp
    total_fp += fp
    total_fn += fn

    fold_reports.append({
        "fold": fold,
        "threshold_m3s": threshold,
        "actual_high_flow": int(actual_high.sum()),
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "miss_rate": miss_rate,
        "baseline_recall": baseline_recall
    })

    result = pd.DataFrame({
        "date": test["date"].values,
        "target_date": test["target_date"].values,
        "actual_discharge": actual.values,
        "rf_prediction": rf_prediction.values,
        "baseline_prediction": baseline.values,
        "threshold": threshold,
        "actual_high": actual_high.values,
        "rf_high": rf_high.values,
        "baseline_high": baseline_high.values,
        "fold": fold
    })

    all_predictions.append(result)

    print("\nFOLD:", fold)
    print("--------------------------------")

    print("Threshold:", round(threshold, 2))
    print("Actual High-Flow:", int(actual_high.sum()))
    print("True Positive:", tp)
    print("False Positive:", fp)
    print("False Negative:", fn)
    print("Precision:", round(precision, 3))
    print("Recall:", round(recall, 3))
    print("F1 Score:", round(f1, 3))
    print("Miss Rate:", round(miss_rate * 100, 2), "%")

# Overall results
results = pd.concat(all_predictions, ignore_index=True)

precision = (
    total_tp / (total_tp + total_fp)
    if total_tp + total_fp else 0
)

recall = (
    total_tp / (total_tp + total_fn)
    if total_tp + total_fn else 0
)

f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall else 0
)

miss_rate = (
    total_fn / (total_tp + total_fn)
    if total_tp + total_fn else 0
)

print("\n" + "=" * 55)
print("OVERALL HIGH-FLOW DETECTION")
print("=" * 55)

print("True Positives:", total_tp)
print("False Positives:", total_fp)
print("False Negatives:", total_fn)

print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))
print("Miss Rate:", round(miss_rate * 100, 2), "%")

# Save reports
pd.DataFrame(fold_reports).to_csv(
    "docs/high_flow_detection_fold_metrics.csv",
    index=False
)

results.to_csv(
    "docs/high_flow_detection_predictions.csv",
    index=False
)

print("\nFILES SAVED")
print("docs/high_flow_detection_fold_metrics.csv")
print("docs/high_flow_detection_predictions.csv")

print("\n===== HIGH-FLOW DETECTION COMPLETED =====")
