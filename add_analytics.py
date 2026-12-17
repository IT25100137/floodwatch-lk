from pathlib import Path

api_path = Path("backend/api.py")
api = api_path.read_text(encoding="utf-8")

if '@app.get("/analytics")' not in api:
    api += '''

@app.get("/analytics")
def analytics():

    data = pd.read_csv(
        "data/kelani_research_dataset.csv"
    )

    data = data.sort_values("date").tail(30)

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
        rainfall[city] = data[column].astype(float).tolist()

    return {
        "dates": data["date"].astype(str).tolist(),
        "discharge": data["discharge_m3s"].astype(float).tolist(),
        "rainfall": rainfall,
        "data_type": "Historical data - latest 30 days"
    }
'''

    api_path.write_text(api, encoding="utf-8")

html_path = Path("frontend/index.html")
html = html_path.read_text(encoding="utf-8")

if "chart.js" not in html.lower():
    html = html.replace(
        "</head>",
        '<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>\n</head>'
    )

panel = '''
<div class="panel">
    <h2>River Discharge Analysis</h2>
    <p>Historical River Discharge - Last 30 Days</p>
    <div style="height:320px">
        <canvas id="dischargeChart"></canvas>
    </div>
</div>

<div class="panel">
    <h2>Rainfall Comparison</h2>
    <p>Rainfall Across Five Cities - Last 30 Days</p>
    <div style="height:350px">
        <canvas id="rainfallChart"></canvas>
    </div>
</div>
'''

if 'id="dischargeChart"' not in html:
    html = html.replace(
        '<div class="panel">\n        <h2>About FloodWatch LK</h2>',
        panel + '\n<div class="panel">\n        <h2>About FloodWatch LK</h2>'
    )

js = '''
async function loadAnalytics() {

    try {

        const response = await fetch("/analytics");
        const data = await response.json();

        if (!response.ok) throw new Error("Analytics unavailable");

        new Chart(document.getElementById("dischargeChart"), {
            type: "line",
            data: {
                labels: data.dates,
                datasets: [{
                    label: "River Discharge (m3/s)",
                    data: data.discharge,
                    borderColor: "#38bdf8",
                    backgroundColor: "rgba(56,189,248,0.15)",
                    fill: true,
                    tension: 0.3
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { labels: { color: "#e5e7eb" } }
                },
                scales: {
                    x: { ticks: { color: "#94a3b8" } },
                    y: { ticks: { color: "#94a3b8" } }
                }
            }
        });

        const names = {
            colombo: "Colombo",
            gampaha: "Gampaha",
            kegalle: "Kegalle",
            nuwara_eliya: "Nuwara Eliya",
            ratnapura: "Ratnapura"
        };

        const datasets = Object.entries(data.rainfall).map(
            ([city, values]) => ({
                label: names[city],
                data: values
            })
        );

        new Chart(document.getElementById("rainfallChart"), {
            type: "bar",
            data: {
                labels: data.dates,
                datasets: datasets
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { labels: { color: "#e5e7eb" } }
                },
                scales: {
                    x: { ticks: { color: "#94a3b8" } },
                    y: { ticks: { color: "#94a3b8" } }
                }
            }
        });

        console.log("Historical charts loaded successfully!");

    } catch(error) {
        console.error("Analytics Error:", error);
    }
}

loadAnalytics();
'''

if "async function loadAnalytics()" not in html:
    html = html.replace("</script>", js + "\n</script>")

html_path.write_text(html, encoding="utf-8")

print("================================")
print("FLOODWATCH LK")
print("ANALYTICS DASHBOARD CREATED")
print("River Discharge Chart: Added")
print("Rainfall Comparison: Added")
print("================================")
