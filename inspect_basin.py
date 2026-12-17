import pandas as pd

weather = pd.read_csv("data/weather_real.csv")

weather["date"] = pd.to_datetime(weather["date"])

selected_cities = [
    "Kegalle",
    "Ratnapura",
    "Gampaha",
    "Colombo",
    "Nuwara Eliya"
]

print("===== FLOODWATCH LK =====")
print("KELANI RIVER WEATHER COVERAGE")
print("------------------------------")

for city in selected_cities:

    city_data = weather[
        weather["city"].str.lower() == city.lower()
    ]

    print("\nCity:", city)
    print("Total Records:", len(city_data))

    if len(city_data) > 0:
        print("Start Date:", city_data["date"].min())
        print("End Date:", city_data["date"].max())
        print("Missing Rainfall:",
              city_data["precipitation_mm"].isnull().sum())

print("\n------------------------------")
print("WEATHER COLUMN INFORMATION")
print(list(weather.columns))

print("\n===== CHECK COMPLETED =====")
