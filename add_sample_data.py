from pathlib import Path

# Add sample data API
api_path = Path("backend/api.py")
api = api_path.read_text(encoding="utf-8")

if '@app.get("/sample-input")' not in api:

    api += '''

@app.get("/sample-input")
def sample_input():

    sample = pd.read_csv(
        "data/kelani_research_dataset.csv"
    )

    sample = sample.sort_values("date").tail(4)
    sample = sample.reset_index(drop=True)

    three_days_ago = sample.iloc[0]
    two_days_ago = sample.iloc[1]
    yesterday = sample.iloc[2]
    today = sample.iloc[3]

    cities = [
        "colombo",
        "gampaha",
        "kegalle",
        "nuwara_eliya",
        "ratnapura"
    ]

    rainfall = {}

    for city in cities:

        column = f"rainfall_{city}_mm"

        rainfall[city] = {
            "today_mm": float(today[column]),
            "yesterday_mm": float(yesterday[column]),
            "two_days_ago_mm": float(two_days_ago[column]),
            "three_days_ago_mm": float(three_days_ago[column])
        }

    return {
        "forecast_date": str(today["date"]),
        "discharge_today_m3s": float(today["discharge_m3s"]),
        "discharge_yesterday_m3s": float(yesterday["discharge_m3s"]),
        "discharge_two_days_ago_m3s": float(two_days_ago["discharge_m3s"]),
        "rainfall": rainfall,
        "data_type": "Historical demonstration data"
    }
'''

    api_path.write_text(api, encoding="utf-8")

# Update frontend
html_path = Path("frontend/index.html")
html = html_path.read_text(encoding="utf-8")

if 'id="sampleStatus"' not in html:
    html = html.replace(
        '<form id="predictionForm">',
        '<p id="sampleStatus" class="notice">Loading historical data...</p>\n<form id="predictionForm">'
    )

sample_script = '''

// Automatically load historical demonstration data
async function loadSampleData() {

    const status = document.getElementById("sampleStatus");

    try {

        const response = await fetch("/sample-input");
        const data = await response.json();

        if (!response.ok) {
            throw new Error("Unable to load historical data");
        }

        document.getElementById("forecast_date").value =
            data.forecast_date;

        document.getElementById("discharge_today").value =
            data.discharge_today_m3s;

        document.getElementById("discharge_yesterday").value =
            data.discharge_yesterday_m3s;

        document.getElementById("discharge_two_days").value =
            data.discharge_two_days_ago_m3s;

        cities.forEach(([key]) => {

            const rain = data.rainfall[key];

            document.getElementById(key+"_today").value =
                rain.today_mm;

            document.getElementById(key+"_yesterday").value =
                rain.yesterday_mm;

            document.getElementById(key+"_two").value =
                rain.two_days_ago_mm;

            document.getElementById(key+"_three").value =
                rain.three_days_ago_mm;

        });

        status.textContent =
            "Historical demonstration data loaded successfully. Latest date: "
            + data.forecast_date
            + ". This is NOT live data.";

    } catch(error) {

        status.textContent =
            "Could not load historical data: " + error.message;

    }
}

loadSampleData();

'''

if "async function loadSampleData()" not in html:
    html = html.replace("</script>", sample_script + "\n</script>")

html_path.write_text(html, encoding="utf-8")

print("Automatic historical data loading added!")
print("Backend updated!")
print("Dashboard updated!")
