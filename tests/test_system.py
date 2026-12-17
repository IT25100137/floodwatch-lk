import json
import urllib.request

BASE = "http://127.0.0.1:8000"

passed = 0
failed = 0

def test_endpoint(name, path, expected=200):

    global passed, failed

    try:

        request = urllib.request.Request(
            BASE + path
        )

        with urllib.request.urlopen(request) as response:

            if response.status == expected:

                print("[PASS]", name)
                passed += 1
                return response.read()

            print("[FAIL]", name)
            failed += 1

    except Exception as error:

        print("[FAIL]", name, error)
        failed += 1

    return None


print("=" * 45)
print("       FLOODWATCH LK")
print("       SYSTEM TESTING")
print("=" * 45)

# 1. Home
test_endpoint("Home API", "/")

# 2. Health
health = test_endpoint("Health Check", "/health")

# 3. Historical Data
sample = test_endpoint("Historical Data API", "/sample-input")

# 4. Analytics
analytics = test_endpoint("Analytics API", "/analytics")

# 5. Map Data
map_data = test_endpoint("Sri Lanka Map API", "/map-data")

# 6. Dashboard
test_endpoint("Dashboard Website", "/dashboard")

# 7. Interactive Map
test_endpoint("Interactive Map", "/map")

# 8. AI Prediction
if sample:

    try:

        data = json.loads(sample)

        payload = {
            "forecast_date": data["forecast_date"],
            "discharge_today_m3s": data["discharge_today_m3s"],
            "discharge_yesterday_m3s": data["discharge_yesterday_m3s"],
            "discharge_two_days_ago_m3s": data["discharge_two_days_ago_m3s"],
            "rainfall": data["rainfall"]
        }

        request = urllib.request.Request(
            BASE + "/predict",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST"
        )

        with urllib.request.urlopen(request) as response:

            result = json.loads(response.read())

            if "predicted_discharge_m3s" in result:

                print("[PASS] AI Prediction API")
                print("Predicted Discharge:",
                      result["predicted_discharge_m3s"], "m3/s")
                print("Risk Level:", result["risk_level"])
                passed += 1

            else:
                print("[FAIL] AI Prediction API")
                failed += 1

    except Exception as error:

        print("[FAIL] AI Prediction API", error)
        failed += 1


print("=" * 45)
print("TEST SUMMARY")
print("=" * 45)

print("Total Passed:", passed)
print("Total Failed:", failed)

if failed == 0:
    print("ALL SYSTEM TESTS PASSED!")
else:
    print("SOME TESTS NEED ATTENTION")

print("=" * 45)

