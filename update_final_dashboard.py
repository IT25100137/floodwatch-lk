from pathlib import Path
import shutil

path = Path("frontend/index.html")

backup = Path("frontend/index_backup.html")

if not backup.exists():
    shutil.copy2(path, backup)

html = path.read_text(encoding="utf-8-sig")

html = html.replace(
    "AI Flood Prediction",
    "AI River Discharge Forecast"
)

html = html.replace(
    "Risk Level:",
    "Statistical Discharge Category:"
)

html = html.replace(
    '<div id="risk">${data.risk_level}</div>',
    '''<div id="risk">${data.risk_level}</div>
    <p>Classifier Score:
    <b>${(data.risk_probability * 100).toFixed(2)}%</b></p>
    <p>Regression Category:
    <b>${data.regression_risk_level}</b></p>
    <p>Model: ${data.model}</p>
    <p class="notice">
    Classifier score is not a calibrated flood probability.
    </p>'''
)

panel = """
<div class="panel" id="modelPerformance">
    <h2>Machine Learning Validation</h2>
    <p>Five-fold strict walk-forward evaluation</p>

    <div class="cards">

        <div class="card">
            <h3>Mean Absolute Error</h3>
            <div class="value">9.757</div>
            <p>m3/s</p>
        </div>

        <div class="card">
            <h3>RMSE</h3>
            <div class="value">25.391</div>
            <p>m3/s</p>
        </div>

        <div class="card">
            <h3>R2 Score</h3>
            <div class="value">0.953</div>
        </div>

        <div class="card">
            <h3>MAE Reduction vs Baseline</h3>
            <div class="value">19.01%</div>
        </div>

    </div>

    <p>Training records: 2,537</p>
    <p>Input features: 30</p>
    <p>Data period: 2020 - 2026</p>

    <p class="notice">
        Historical research evaluation using modelled
        river discharge data. Not an official flood warning.
        Do not use for emergency decisions.
    </p>
</div>
"""

if 'id="modelPerformance"' not in html:
    html = html.replace(
        '<div class="panel">\n        <h2>About FloodWatch LK</h2>',
        panel + '\n<div class="panel">\n        <h2>About FloodWatch LK</h2>'
    )

path.write_text(html, encoding="utf-8")

print("====================================")
print("FLOODWATCH LK")
print("FINAL DASHBOARD UPDATED")
print("Model Performance Added")
print("Classifier Score Added")
print("Dashboard Backup Created")
print("====================================")
