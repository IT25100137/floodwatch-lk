import pandas as pd

# Read datasets
weather = pd.read_csv("data/weather_real.csv")
river = pd.read_csv("data/river_discharge_real.csv")

# Convert dates
weather["date"] = pd.to_datetime(weather["date"])
river["date"] = pd.to_datetime(river["date"])

# Select candidate weather locations
cities = [
    "Kegalle",
    "Ratnapura",
    "Gampaha",
    "Colombo",
    "Nuwara Eliya"
]

weather = weather[weather["city"].isin(cities)].copy()

# Select Kelani River
kelani = river[
    river["river"].str.contains(
        "Kelani", case=False, na=False
    )
].copy()

# Convert rainfall records into separate columns
rainfall = weather.pivot(
    index="date",
    columns="city",
    values="precipitation_mm"
)

# Rename columns
rainfall.columns = [
    "rainfall_" + city.lower().replace(" ", "_") + "_mm"
    for city in rainfall.columns
]

rainfall = rainfall.reset_index()

# Select discharge columns
kelani = kelani[
    ["date", "discharge_m3s"]
]

# Combine datasets using date
dataset = pd.merge(
    rainfall,
    kelani,
    on="date",
    how="inner"
)

# Sort by date
dataset = dataset.sort_values("date")

# Save combined dataset
dataset.to_csv(
    "data/kelani_research_dataset.csv",
    index=False
)

# Display results
print("===== FLOODWATCH LK =====")
print("KELANI RESEARCH DATASET")
print("----------------------------")

print("Total Records:", len(dataset))

print("\nColumns:")
print(list(dataset.columns))

print("\nFirst 10 Records:")
print(dataset.head(10).to_string(index=False))

print("\nMissing Values:")
print(dataset.isnull().sum())

print("\nDate Range:")
print(dataset["date"].min(), "to", dataset["date"].max())

print("\nSaved Successfully:")
print("data/kelani_research_dataset.csv")

print("============================")
