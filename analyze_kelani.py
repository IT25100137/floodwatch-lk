import pandas as pd

df = pd.read_csv("data/kelani_research_dataset.csv")

df["date"] = pd.to_datetime(df["date"])

rainfall_columns = [
    col for col in df.columns
    if col.startswith("rainfall_")
]

print("===== FLOODWATCH LK =====")
print("EXPLORATORY DATA ANALYSIS")
print("============================")

print("\n1. DATASET INFORMATION")
print("Total Records:", len(df))
print("Start Date:", df["date"].min())
print("End Date:", df["date"].max())

print("\n2. RAINFALL STATISTICS")
print(df[rainfall_columns].describe().round(2))

print("\n3. RIVER DISCHARGE STATISTICS")
print(df["discharge_m3s"].describe().round(2))

print("\n4. AVERAGE RAINFALL BY CITY")
print(df[rainfall_columns].mean().round(2))

print("\n5. DATA QUALITY CHECK")

print("Missing Values:", df.isnull().sum().sum())
print("Duplicate Dates:", df["date"].duplicated().sum())
print("Negative Rainfall Values:",
      (df[rainfall_columns] < 0).sum().sum())

print("Negative Discharge Values:",
      (df["discharge_m3s"] < 0).sum())

date_gaps = df["date"].diff().dt.days
print("Missing Calendar Days:",
      int((date_gaps > 1).sum()))

print("\n6. RAINFALL AND DISCHARGE CORRELATION")

correlation = df[
    rainfall_columns + ["discharge_m3s"]
].corr()

print(correlation["discharge_m3s"].round(3))

print("\n7. SAVE CORRELATION REPORT")

correlation.to_csv("docs/correlation_report.csv")

print("Saved: docs/correlation_report.csv")

print("\n===== EDA COMPLETED =====")
