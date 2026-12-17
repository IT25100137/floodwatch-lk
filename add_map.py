from pathlib import Path

api_path = Path("backend/api.py")
api = api_path.read_text(encoding="utf-8")

if '@app.get("/map-data")' not in api:

    api += '''

@app.get("/map-data")
def map_data():

    data = pd.read_csv(
        "data/kelani_research_dataset.csv"
    )

    latest = data.sort_values("date").iloc[-1]

    stations = [
        {
            "name": "Colombo",
            "lat": 6.9271,
            "lon": 79.8612,
            "rainfall_mm": float(latest["rainfall_colombo_mm"])
        },
        {
            "name": "Gampaha",
            "lat": 7.0917,
            "lon": 79.9997,
            "rainfall_mm": float(latest["rainfall_gampaha_mm"])
        },
        {
            "name": "Kegalle",
            "lat": 7.2513,
            "lon": 80.3464,
            "rainfall_mm": float(latest["rainfall_kegalle_mm"])
        },
        {
            "name": "Nuwara Eliya",
            "lat": 6.9497,
            "lon": 80.7891,
            "rainfall_mm": float(latest["rainfall_nuwara_eliya_mm"])
        },
        {
            "name": "Ratnapura",
            "lat": 6.6828,
            "lon": 80.3992,
            "rainfall_mm": float(latest["rainfall_ratnapura_mm"])
        }
    ]

    return {
        "date": str(latest["date"]),
        "river": {
            "name": "Kelani River Monitoring Point",
            "lat": 6.925,
            "lon": 79.975,
            "discharge_m3s": float(latest["discharge_m3s"])
        },
        "stations": stations,
        "data_type": "Historical demonstration data"
    }


@app.get("/map")
def flood_map():
    return FileResponse("frontend/map.html")
'''

    api_path.write_text(api, encoding="utf-8")


map_html = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FloodWatch LK - Sri Lanka Map</title>

<link rel="stylesheet"
href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>

<style>
body {
    margin: 0;
    background: #0b1220;
    color: white;
    font-family: Arial, sans-serif;
}

header {
    padding: 22px 5%;
    background: #111c30;
}

h1 { color: #38bdf8; }

.container {
    padding: 25px;
    max-width: 1200px;
    margin: auto;
}

#map {
    height: 580px;
    width: 100%;
    border-radius: 12px;
    border: 2px solid #293c59;
}

.info {
    background: #17243a;
    padding: 18px;
    margin-bottom: 20px;
    border-radius: 10px;
}

a { color: #38bdf8; }

.status { color: #fbbf24; }

.leaflet-popup-content-wrapper {
    border-radius: 9px;
}
</style>
</head>

<body>

<header>
    <h1>🌊 FLOODWATCH LK</h1>
    <p>Interactive Sri Lanka Weather & River Monitoring Map</p>
    <a href="/dashboard">← Back to Dashboard</a>
</header>

<div class="container">

    <div class="info">
        <h2>Kelani River Monitoring Network</h2>
        <p id="status" class="status">Loading map information...</p>
        <p>Blue markers: Weather data locations</p>
        <p>Red marker: Kelani River monitoring point</p>
    </div>

    <div id="map"></div>

    <div class="info">
        <h3>About this map</h3>
        <p>
        This map displays historical rainfall information
        from five weather locations and one Kelani River
        monitoring point.
        </p>
        <p>
        Historical demonstration data only.
        Not a live monitoring or official flood-warning system.
        </p>
    </div>

</div>

<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>

<script>

const map = L.map("map").setView([7.0, 80.1], 8);

L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    attribution: "&copy; OpenStreetMap contributors",
    maxZoom: 18
}).addTo(map);

async function loadMapData() {

    const status = document.getElementById("status");

    try {

        const response = await fetch("/map-data");
        const data = await response.json();

        if (!response.ok) {
            throw new Error("Unable to load map data");
        }

        const bounds = [];

        const river = data.river;

        L.circleMarker(
            [river.lat, river.lon],
            {
                radius: 12,
                color: "#ef4444",
                fillColor: "#ef4444",
                fillOpacity: 0.9
            }
        )
        .addTo(map)
        .bindPopup(`
            <h3>${river.name}</h3>
            <p>Discharge: ${river.discharge_m3s} m³/s</p>
            <p>Date: ${data.date}</p>
        `);

        bounds.push([river.lat, river.lon]);

        data.stations.forEach(station => {

            L.circleMarker(
                [station.lat, station.lon],
                {
                    radius: 9,
                    color: "#38bdf8",
                    fillColor: "#0284c7",
                    fillOpacity: 0.9
                }
            )
            .addTo(map)
            .bindPopup(`
                <h3>${station.name}</h3>
                <p>Rainfall: ${station.rainfall_mm} mm</p>
                <p>Date: ${data.date}</p>
                <p>Historical weather location</p>
            `);

            bounds.push([station.lat, station.lon]);

        });

        map.fitBounds(bounds, {padding: [30, 30]});

        status.textContent =
            "Historical map data loaded. Latest date: "
            + data.date
            + " | Not live data.";

    } catch(error) {

        status.textContent = "Map Error: " + error.message;

    }
}

loadMapData();

</script>

</body>
</html>
"""

Path("frontend/map.html").write_text(
    map_html,
    encoding="utf-8"
)

# Add map navigation to main dashboard
dashboard_path = Path("frontend/index.html")
dashboard = dashboard_path.read_text(encoding="utf-8")

if 'href="/map"' not in dashboard:

    dashboard = dashboard.replace(
        "</header>",
        '<div style="padding:15px 6%;background:#17243a;">'
        '<a href="/map" style="color:#38bdf8;font-weight:bold;">'
        '🌍 Open Interactive Sri Lanka Map →</a></div></header>'
    )

dashboard_path.write_text(dashboard, encoding="utf-8")

print("================================")
print("FLOODWATCH LK")
print("INTERACTIVE MAP CREATED")
print("5 Weather Locations Added")
print("Kelani River Location Added")
print("Map API Created")
print("================================")
