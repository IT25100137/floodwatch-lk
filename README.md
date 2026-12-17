# FloodWatch LK

AI-Powered River Discharge Forecasting and Flood Risk Monitoring - Sri Lanka

## Overview

FloodWatch LK is an end-to-end machine learning research project designed to forecast next-day river discharge for the Kelani River using historical rainfall and discharge data.

## Key Features

- Next-day river discharge forecasting
- Random Forest Regression
- Random Forest Classification
- Historical rainfall analytics
- Interactive Sri Lanka map
- FastAPI REST API
- Interactive web dashboard
- Automated system testing
- Walk-forward model validation

## Dataset

- Historical period: 2020-2026
- Historical daily records: 2,541
- Machine learning training records: 2,537
- Input features: 30
- Five weather locations

## Research Results

Five-fold strict walk-forward regression evaluation:

| Metric | Random Forest | Persistence Baseline |
|---|---:|---:|
| MAE | 9.757 | 12.047 |
| RMSE | 25.391 | 27.961 |
| R2 | 0.953 | 0.943 |

MAE reduction compared with baseline: 19.01%.

## Research Visualization

![Research Results](docs/final_research_report.png)

![Classification Experiment](docs/final_confusion_matrix.png)

The classification figure represents a separate validation experiment, not an independent test of the deployed classifier.

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- FastAPI
- Uvicorn
- HTML, CSS, JavaScript
- Chart.js
- Leaflet.js

## Run Locally

Install dependencies:

    python -m pip install -r requirements.txt

Start the application:

    python -m uvicorn backend.api:app --reload

Dashboard:

http://127.0.0.1:8000/dashboard

API Documentation:

http://127.0.0.1:8000/docs

## Testing

With the API running:

    python tests/final_system_test.py

Final system test results: 12 passed, 0 failed.

## Data Sources

- Open-Meteo
- Copernicus GloFAS
- Lanka Data Tracker

See docs/DATA_SOURCES.md for data attribution and limitations.

## Disclaimer

This project is an educational research prototype using historical modelled river discharge estimates.

It is not a real-time monitoring system or an official flood warning service. It must not be used for emergency decisions.

Extreme discharge events can be substantially underpredicted.

## Future Improvements

- Live data integration
- Official river gauge validation
- Multi-river forecasting
- Extended forecast horizons
- Automated retraining
- CI/CD pipeline
