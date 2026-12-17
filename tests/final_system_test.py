import json
import urllib.request
import urllib.error
import math
from datetime import date, timedelta

BASE = "http://127.0.0.1:8000"

passed = 0
failed = 0

def request(path, payload=None):
    body = None if payload is None else json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(
        BASE + path,
        data=body,
        headers={"Content-Type": "application/json"}
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            return response.status, response.read().decode("utf-8")

    except urllib.error.HTTPError as error:
        return error.code, error.read().decode("utf-8")

def check(name, condition):
    global passed, failed

    if condition:
        passed += 1
        print("[PASS]", name)
    else:
        failed += 1
        print("[FAIL]", name)

print("=" * 50)
print("FLOODWATCH LK - FINAL SYSTEM TEST")
print("=" * 50)

# 1. Home API
status, body = request("/")
check("Home API", status == 200)

# 2. Model health
status, body = request("/health")
health = json.loads(body)

check(
    "Both Final AI Models Loaded",
    status == 200
    and health.get("regression_model_loaded")
    and health.get("classification_model_loaded")
    and health.get("feature_count") == 30
)

# 3. Historical data
status, body = request("/sample-input")
sample = json.loads(body)

check(
    "Historical Data API",
    status == 200 and len(sample.get("rainfall", {})) == 5
)

# 4. Analytics
status, body = request("/analytics")
analytics = json.loads(body)

check(
    "Historical Analytics",
    status == 200
    and len(analytics.get("dates", [])) == 30
    and len(analytics.get("discharge", [])) == 30
)

# 5. Map data
status, body = request("/map-data")
map_data = json.loads(body)

check(
    "Interactive Map Data",
    status == 200
    and len(map_data.get("stations", [])) == 5
)

# 6. Dashboard
status, body = request("/dashboard")

check(
    "Final Dashboard",
    status == 200
    and "modelPerformance" in body
    and "Classifier Score" in body
    and "dischargeChart" in body
    and "rainfallChart" in body
)

# 7. Interactive map
status, body = request("/map")
check("Sri Lanka Map Page", status == 200)

# 8. AI prediction
payload = {
    "forecast_date": sample["forecast_date"],
    "discharge_today_m3s": sample["discharge_today_m3s"],
    "discharge_yesterday_m3s": sample["discharge_yesterday_m3s"],
    "discharge_two_days_ago_m3s": sample["discharge_two_days_ago_m3s"],
    "rainfall": sample["rainfall"]
}

status, body = request("/predict", payload)
prediction = json.loads(body)

check(
    "AI Discharge Prediction",
    status == 200
    and math.isfinite(prediction.get("predicted_discharge_m3s", -1))
    and prediction.get("predicted_discharge_m3s", -1) >= 0
)

# 9. Classification output
check(
    "AI Classification",
    prediction.get("risk_level") in [
        "LOW", "MODERATE", "HIGH", "VERY HIGH"
    ]
    and 0 <= prediction.get("risk_probability", -1) <= 1
)

# 10. Forecast date
expected_date = str(
    date.fromisoformat(sample["forecast_date"])
    + timedelta(days=1)
)

check(
    "Next-Day Forecast Alignment",
    prediction.get("forecast_date") == expected_date
)

# 11. Invalid negative input
invalid = payload.copy()
invalid["discharge_today_m3s"] = -100

status, body = request("/predict", invalid)
check("Negative Input Rejected", status == 422)

# 12. Missing rainfall location
invalid = payload.copy()
invalid["rainfall"] = payload["rainfall"].copy()
invalid["rainfall"].pop("colombo")

status, body = request("/predict", invalid)
check("Missing Rainfall Rejected", status == 400)

print("\n" + "=" * 50)
print("FINAL TEST SUMMARY")
print("=" * 50)
print("Total Tests:", passed + failed)
print("Passed:", passed)
print("Failed:", failed)

if failed == 0:
    print("ALL FINAL SYSTEM TESTS PASSED!")
else:
    print("SOME TESTS REQUIRE ATTENTION")

print("=" * 50)

raise SystemExit(1 if failed else 0)
