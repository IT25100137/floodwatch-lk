import pandas as pd

df = pd.read_csv("data/river_discharge_real.csv")

print("===== RIVER DISCHARGE ANALYSIS =====")

print("\nTotal Records:", len(df))

print("\nColumn Names:")
print(list(df.columns))

print("\nFirst 10 Records:")
print(df.head(10).to_string(index=False))

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:", df.duplicated().sum())

print("\n====================================")
