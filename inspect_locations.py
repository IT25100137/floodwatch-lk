import pandas as pd

river = pd.read_csv("data/river_discharge_real.csv")
weather = pd.read_csv("data/weather_real.csv")

river["date"] = pd.to_datetime(river["date"], errors="coerce")
weather["date"] = pd.to_datetime(weather["date"], errors="coerce")

print("===== FLOODWATCH LK =====")

print("\n1. AVAILABLE RIVERS")
print(river["river"].dropna().unique())

kelani = river[
    river["river"].str.contains("Kelani", case=False, na=False)
]

print("\n2. KELANI RIVER INFORMATION")
print("Total Records:", len(kelani))

if len(kelani) > 0:
    print("First Date:", kelani["date"].min())
    print("Last Date:", kelani["date"].max())
    print("\nFirst 5 Records:")
    print(kelani.head().to_string(index=False))

print("\n3. AVAILABLE WEATHER CITIES")
print(sorted(weather["city"].dropna().unique()))

print("\n4. WEATHER DATE RANGE")
print("First Date:", weather["date"].min())
print("Last Date:", weather["date"].max())

print("\n5. COMMON DATES")
river_dates = set(kelani["date"].dropna().dt.date)
weather_dates = set(weather["date"].dropna().dt.date)

common_dates = river_dates.intersection(weather_dates)

print("Matching Dates:", len(common_dates))

print("\n===== INSPECTION COMPLETED =====")
