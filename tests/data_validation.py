import pandas as pd
import numpy as np
import joblib

print("=" * 50)
print("       FLOODWATCH LK")
print("       DATA VALIDATION")
print("=" * 50)

raw = pd.read_csv("data/kelani_research_dataset.csv")
df = pd.read_csv("data/kelani_ml_dataset.csv")

raw["date"] = pd.to_datetime(raw["date"])
df["date"] = pd.to_datetime(df["date"])
df["target_date"] = pd.to_datetime(df["target_date"])

checks = []

def check(name, condition):
    checks.append(bool(condition))
    print(("[PASS] " if condition else "[FAIL] ") + name)

# 1. Date checks
check(
    "Raw dates are sorted",
    raw["date"].is_monotonic_increasing
)

check(
    "Raw dates are unique",
    raw["date"].is_unique
)

check(
    "ML dates are unique",
    df["date"].is_unique
)

# 2. Consecutive date validation
check(
    "No missing calendar days",
    (raw["date"].diff().dropna() == pd.Timedelta(days=1)).all()
)

check(
    "Target date is exactly next day",
    (df["target_date"] == df["date"] + pd.Timedelta(days=1)).all()
)

# 3. Target alignment
lookup = raw.set_index("date")["discharge_m3s"]

expected = df["target_date"].map(lookup)

check(
    "Next-day discharge target is correctly aligned",
    expected.notna().all()
    and np.allclose(
        expected.to_numpy(),
        df["target_discharge_next_day_m3s"].to_numpy()
    )
)

# 4. Rainfall lag checks
rainfall_columns = [
    c for c in raw.columns if c.startswith("rainfall_")
]

raw_indexed = raw.set_index("date")

for col in rainfall_columns:

    for lag in range(1, 4):

        feature = f"{col}_lag_{lag}d"

        expected_lag = (
            df["date"] - pd.Timedelta(days=lag)
        ).map(raw_indexed[col])

        check(
            feature + " correctly aligned",
            feature in df.columns
            and np.allclose(
                expected_lag.to_numpy(),
                df[feature].to_numpy()
            )
        )

    expected_sum = sum(
        (df["date"] - pd.Timedelta(days=i)).map(raw_indexed[col])
        for i in range(3)
    )

    check(
        col + " 3-day rainfall total correctly aligned",
        np.allclose(
            expected_sum.to_numpy(),
            df[f"{col}_sum_3d"].to_numpy()
        )
    )

# 5. Discharge lag checks
for lag in range(1, 3):

    feature = f"discharge_lag_{lag}d"

    expected_lag = (
        df["date"] - pd.Timedelta(days=lag)
    ).map(raw_indexed["discharge_m3s"])

    check(
        feature + " correctly aligned",
        np.allclose(
            expected_lag.to_numpy(),
            df[feature].to_numpy()
        )
    )

# 6. Improved model feature checks
saved = joblib.load("models/kelani_change_model.joblib")

features = saved["features"]

forbidden = [
    "date",
    "target_date",
    "target_discharge_next_day_m3s",
    "discharge_change"
]

check(
    "No target/date columns in model features",
    not any(f in forbidden for f in features)
)

check(
    "All model features exist in dataset",
    all(
        f in df.columns or f in ["season_sin", "season_cos"]
        for f in features
    )
)

# 7. Missing values
check(
    "No missing values in ML dataset",
    not df.isnull().any().any()
)

print("\n================================")
print("VALIDATION SUMMARY")
print("================================")

print("Passed:", sum(checks))
print("Failed:", len(checks) - sum(checks))

if all(checks):
    print("ALL DATA VALIDATION CHECKS PASSED!")
else:
    print("PLEASE REVIEW FAILED CHECKS")

print("================================")
