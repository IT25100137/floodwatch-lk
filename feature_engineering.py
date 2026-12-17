import pandas as pd

# Load combined dataset
df = pd.read_csv("data/kelani_research_dataset.csv")

df["date"] = pd.to_datetime(df["date"])

df = df.sort_values("date").reset_index(drop=True)

# Identify rainfall columns
rainfall_columns = [
    col for col in df.columns
    if col.startswith("rainfall_")
]

# Create rainfall lag features
for col in rainfall_columns:

    for lag in range(1, 4):
        df[f"{col}_lag_{lag}d"] = df[col].shift(lag)

    # Previous 3-day rainfall total, including current day
    df[f"{col}_sum_3d"] = (
        df[col].rolling(window=3).sum()
    )

# Create previous river discharge features
for lag in range(1, 3):

    df[f"discharge_lag_{lag}d"] = (
        df["discharge_m3s"].shift(lag)
    )

# Create next-day prediction target
df["target_date"] = df["date"].shift(-1)

df["target_discharge_next_day_m3s"] = (
    df["discharge_m3s"].shift(-1)
)

# Remove rows without complete features or target
df = df.dropna().reset_index(drop=True)

# Save Machine Learning dataset
df.to_csv(
    "data/kelani_ml_dataset.csv",
    index=False
)

print("===== FLOODWATCH LK =====")
print("FEATURE ENGINEERING COMPLETED")
print("------------------------------")

print("Original Dataset: 2541 records")
print("ML Dataset:", len(df), "records")

print("\nTotal Features:", len(df.columns))

print("\nFeature Names:")
print(list(df.columns))

print("\nFirst 5 Records:")

print(
    df[
        [
            "date",
            "target_date",
            "discharge_m3s",
            "discharge_lag_1d",
            "target_discharge_next_day_m3s"
        ]
    ].head().to_string(index=False)
)

print("\nSaved Successfully:")
print("data/kelani_ml_dataset.csv")

print("==============================")
