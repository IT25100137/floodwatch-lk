import pandas as pd

df = pd.read_csv("data/kelani_ml_dataset.csv")

df["date"] = pd.to_datetime(df["date"])
df["target_date"] = pd.to_datetime(df["target_date"])

peak = df[
    df["target_date"] == "2025-11-29"
]

print("=" * 55)
print("FLOODWATCH LK")
print("PEAK DATE ALIGNMENT CHECK")
print("=" * 55)

if len(peak) != 1:
    raise ValueError("Peak record not found uniquely!")

row = peak.iloc[0]

print("\nPREDICTION DATE INFORMATION")
print("--------------------------------")
print("Input Data Date:", row["date"].date())
print("Target Date:", row["target_date"].date())
print("Previous Discharge:", row["discharge_m3s"])
print("Actual Next-day Discharge:",
      row["target_discharge_next_day_m3s"])

print("\nRAINFALL INPUTS")
print("--------------------------------")

for col in df.columns:
    if col.startswith("rainfall_") and (
        col.endswith("_mm") or
        "_sum_3d" in col or
        "_lag_" in col
    ):
        print(col, ":", row[col])

print("\nDISCHARGE LAGS")
print("--------------------------------")

print("Lag 1:", row["discharge_lag_1d"])
print("Lag 2:", row["discharge_lag_2d"])

print("\nDATE ALIGNMENT")
print("--------------------------------")

if row["target_date"] == row["date"] + pd.Timedelta(days=1):
    print("PASS: Input date and target date aligned.")
else:
    print("FAIL: Date alignment problem.")

print("\n===== ALIGNMENT CHECK COMPLETED =====")
