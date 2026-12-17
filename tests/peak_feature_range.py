import pandas as pd
import numpy as np

from sklearn.model_selection import TimeSeriesSplit

print("=" * 55)
print("FLOODWATCH LK")
print("OUT-OF-RANGE FEATURE DETECTION")
print("=" * 55)

df = pd.read_csv("data/kelani_ml_dataset.csv")

df["date"] = pd.to_datetime(df["date"])
df["target_date"] = pd.to_datetime(df["target_date"])

df = df.sort_values("date").reset_index(drop=True)

# Seasonal features
day = df["date"].dt.day_of_year

df["season_sin"] = np.sin(2 * np.pi * day / 365.25)
df["season_cos"] = np.cos(2 * np.pi * day / 365.25)

# Features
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

# Fifth chronological fold
tscv = TimeSeriesSplit(n_splits=5)
folds = list(tscv.split(X))

train_idx, test_idx = folds[4]

train = X.iloc[train_idx]

# November 29 peak prediction input
peak_idx = df.index[
    df["target_date"] == pd.Timestamp("2025-11-29")
]

if len(peak_idx) != 1:
    raise ValueError("Peak event not found uniquely!")

peak_idx = peak_idx[0]

peak = X.iloc[peak_idx]

# Compare each feature with training range
report = pd.DataFrame({
    "feature": features,
    "training_min": train.min().values,
    "training_max": train.max().values,
    "peak_event_value": peak.values
})

report["outside_training_range"] = (
    (report["peak_event_value"] < report["training_min"]) |
    (report["peak_event_value"] > report["training_max"])
)

report["range_difference"] = np.where(
    report["peak_event_value"] > report["training_max"],
    report["peak_event_value"] - report["training_max"],
    np.where(
        report["peak_event_value"] < report["training_min"],
        report["training_min"] - report["peak_event_value"],
        0
    )
)

outside = report[
    report["outside_training_range"]
].sort_values(
    "range_difference",
    ascending=False
)

print("\nTRAINING PERIOD")
print("--------------------------------")
print("Training Records:", len(train_idx))
print("Training End:", df.iloc[train_idx[-1]]["date"].date())

print("\nPEAK EVENT")
print("--------------------------------")
print("Target Date:", df.iloc[peak_idx]["target_date"].date())

print("\nFEATURE ANALYSIS")
print("--------------------------------")
print("Total Features:", len(features))
print("Out-of-Range Features:", len(outside))

if len(outside) > 0:
    print("\nOUT-OF-RANGE FEATURES:")
    print(
        outside.round(3).to_string(index=False)
    )
else:
    print("All features are within training ranges.")

# Save reports
report.to_csv(
    "docs/peak_feature_range_report.csv",
    index=False
)

outside.to_csv(
    "docs/peak_out_of_range_features.csv",
    index=False
)

print("\nFILES SAVED")
print("docs/peak_feature_range_report.csv")
print("docs/peak_out_of_range_features.csv")

print("\n===== FEATURE RANGE CHECK COMPLETED =====")
