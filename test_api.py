import pandas as pd
import json
import urllib.request

# Load historical research data
df = pd.read_csv("data/kelani_research_dataset.csv")

df = df.sort_values("date").reset_index(drop=True)

history = df.tail(4).reset_index(drop=True)

three_days_ago = history.iloc[0]
two_days_ago = history.iloc[1]
yesterday = history.iloc[2]
today = history.iloc[3]

cities = [
    "colombo",
    "gampaha",
    "kegalle",
    "nuwara_eliya",
    "ratnapura"
]

rainfall_data = {}

for city in cities:

    column = f"rainfall_{city}_mm"

    rainfall_data[city] = {
        "today_mm": float(today[column]),
        "yesterday_mm": float(yesterday[column]),
        "two_days_ago_mm": float(two_days_ago[column]),
        "three_days_ago_mm": float(three_days_ago[column])
    }

payload = {
    "forecast_date": str(today["date"]),
    "discharge_today_m3s": float(today["discharge_m3s"]),
    "discharge_yesterday_m3s": float(yesterday["discharge_m3s"]),
    "discharge_two_days_ago_m3s": float(two_days_ago["discharge_m3s"]),
    "rainfall": rainfall_data
}

request = urllib.request.Request(
    "http://127.0.0.1:8000/predict",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST"
)

print("===== FLOODWATCH LK =====")
print("Testing AI Prediction API")
print("Input Data Date:", today["date"])

try:

    with urllib.request.urlopen(request) as response:

        result = json.loads(response.read().decode())

        print("\nAI PREDICTION RESULT")
        print(json.dumps(result, indent=4))

        print("\nAPI TEST SUCCESSFUL!")

except Exception as error:

    print("\nAPI TEST FAILED")
    print(error)

print("==========================")
