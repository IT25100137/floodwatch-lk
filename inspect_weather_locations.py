import pandas as pd
from math import radians, sin, cos, sqrt, atan2

weather = pd.read_csv("data/weather_real.csv")
river = pd.read_csv("data/river_discharge_real.csv")

selected_cities = [
    "Kegalle",
    "Ratnapura",
    "Gampaha",
    "Colombo",
    "Nuwara Eliya"
]

kelani = river[
    river["river"].str.contains("Kelani", case=False, na=False)
]

river_lat = kelani.iloc[0]["latitude"]
river_lon = kelani.iloc[0]["longitude"]

def calculate_distance(lat1, lon1, lat2, lon2):

    earth_radius = 6371

    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)

    a = (
        sin(dlat / 2) ** 2
        + cos(radians(lat1))
        * cos(radians(lat2))
        * sin(dlon / 2) ** 2
    )

    return 2 * earth_radius * atan2(sqrt(a), sqrt(1 - a))


print("===== FLOODWATCH LK =====")
print("WEATHER LOCATION ANALYSIS")
print("River Point:", river_lat, river_lon)

for city in selected_cities:

    city_data = weather[
        weather["city"].str.lower() == city.lower()
    ]

    if len(city_data) == 0:
        print("\n", city, "- NO DATA")
        continue

    location = city_data.iloc[0]

    lat = location["latitude"]
    lon = location["longitude"]

    distance = calculate_distance(
        river_lat, river_lon, lat, lon
    )

    print("\nCity:", city)
    print("Latitude:", lat)
    print("Longitude:", lon)
    print("Records:", len(city_data))
    print("Distance from River Point:", round(distance, 2), "km")

print("\n===== ANALYSIS COMPLETED =====")
