from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import numpy as np
import joblib

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "kelani_research_dataset.csv"
ML_DATA_PATH = BASE_DIR / "data" / "kelani_ml_dataset.csv"

# Load final regression model
regression_saved = joblib.load(
    BASE_DIR / "models" / "floodwatch_final_regression.joblib"
)

regression_model = regression_saved["model"]
features = regression_saved["features"]

# Load final classification model
classification_saved = joblib.load(
    BASE_DIR / "models" / "floodwatch_final_classifier.joblib"
)

classification_model = classification_saved["model"]
classification_features = classification_saved["features"]

thresholds = classification_saved["thresholds"]

risk_labels = [
    "LOW",
    "MODERATE",
    "HIGH",
    "VERY HIGH"
]

# Verify model feature compatibility
if features != classification_features:
    raise RuntimeError("Regression and classification features do not match!")

# Initialize FastAPI
app = FastAPI(
    title="FloodWatch LK API",
    description="AI-powered Kelani River discharge forecasting research prototype.",
    version="2.0.0"
)

# Rainfall input structure
class RainfallHistory(BaseModel):

    today_mm: float = Field(ge=0)
    yesterday_mm: float = Field(ge=0)
    two_days_ago_mm: float = Field(ge=0)
    three_days_ago_mm: float = Field(ge=0)


# Prediction request
class PredictionRequest(BaseModel):

    forecast_date: date

    discharge_today_m3s: float = Field(ge=0)
    discharge_yesterday_m3s: float = Field(ge=0)
    discharge_two_days_ago_m3s: float = Field(ge=0)

    rainfall: dict[str, RainfallHistory]


# Risk classification from predicted discharge
def classify_discharge(discharge):

    if discharge <= thresholds[0]:
        return "LOW"

    elif discharge <= thresholds[1]:
        return "MODERATE"

    elif discharge <= thresholds[2]:
        return "HIGH"

    return "VERY HIGH"


# Home endpoint
@app.get("/")
def home():

    return {
        "project": "FloodWatch LK",
        "description": "AI-Powered River Discharge Forecasting",
        "river": "Kelani River",
        "status": "Running",
        "version": "2.0.0"
    }


# Health endpoint
@app.get("/health")
def health():

    return {
        "status": "healthy",
        "regression_model_loaded": True,
        "classification_model_loaded": True,
        "feature_count": len(features)
    }


# Prediction endpoint
@app.post("/predict")
def predict(request: PredictionRequest):

    try:

        city_names = [
            "colombo",
            "gampaha",
            "kegalle",
            "nuwara_eliya",
            "ratnapura"
        ]

        # Validate rainfall locations
        missing_cities = [
            city for city in city_names
            if city not in request.rainfall
        ]

        if missing_cities:

            raise HTTPException(
                status_code=400,
                detail=f"Missing rainfall data: {missing_cities}"
            )

        input_data = {}

        # Rainfall features
        for city in city_names:

            rain = request.rainfall[city]

            prefix = f"rainfall_{city}_mm"

            input_data[prefix] = rain.today_mm

            input_data[f"{prefix}_lag_1d"] = (
                rain.yesterday_mm
            )

            input_data[f"{prefix}_lag_2d"] = (
                rain.two_days_ago_mm
            )

            input_data[f"{prefix}_lag_3d"] = (
                rain.three_days_ago_mm
            )

            input_data[f"{prefix}_sum_3d"] = (
                rain.today_mm
                + rain.yesterday_mm
                + rain.two_days_ago_mm
            )

        # Discharge features
        input_data["discharge_m3s"] = (
            request.discharge_today_m3s
        )

        input_data["discharge_lag_1d"] = (
            request.discharge_yesterday_m3s
        )

        input_data["discharge_lag_2d"] = (
            request.discharge_two_days_ago_m3s
        )

        # Seasonal features
        day = request.forecast_date.timetuple().tm_yday

        input_data["season_sin"] = np.sin(
            2 * np.pi * day / 365.25
        )

        input_data["season_cos"] = np.cos(
            2 * np.pi * day / 365.25
        )

        # Arrange features
        X = pd.DataFrame(
            [input_data],
            columns=features
        )

        if X.isnull().any().any():
            raise ValueError("Missing model input features!")

        # Regression prediction
        predicted_change = float(
            regression_model.predict(X)[0]
        )

        predicted_discharge = max(
            0.0,
            request.discharge_today_m3s + predicted_change
        )

        # Classification prediction
        predicted_class = int(
            classification_model.predict(X)[0]
        )

        risk_level = risk_labels[predicted_class]

        # Classification probability
        probabilities = classification_model.predict_proba(X)[0]

        risk_probability = float(
            probabilities[predicted_class]
        )

        # Independent discharge-based risk category
        regression_risk = classify_discharge(
            predicted_discharge
        )

        return {

            "project": "FloodWatch LK",

            "river": "Kelani River",

            "current_date": str(request.forecast_date),

            "forecast_date": str(
                request.forecast_date + timedelta(days=1)
            ),

            "current_discharge_m3s": (
                request.discharge_today_m3s
            ),

            "predicted_discharge_m3s": round(
                predicted_discharge, 2
            ),

            "predicted_change_m3s": round(
                predicted_change, 2
            ),

            "risk_level": risk_level,

            "risk_probability": round(
                risk_probability, 4
            ),

            "regression_risk_level": regression_risk,

            "model": "Final Random Forest Regression + Classification",

            "warning": (
                "Research prototype only. "
                "Not an official flood warning."
            )
        }

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# Dashboard endpoint
@app.get("/dashboard")
def dashboard():

    return FileResponse(
        str(BASE_DIR / "frontend" / "index.html")
    )


# Historical sample input
@app.get("/sample-input")
def sample_input():

    sample = pd.read_csv(DATA_PATH)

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


# Analytics endpoint
@app.get("/analytics")
def analytics():

    data = pd.read_csv(DATA_PATH)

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


# Map data endpoint
@app.get("/map-data")
def map_data():

    data = pd.read_csv(DATA_PATH)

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


# Map endpoint
@app.get("/map")
def flood_map():

    return FileResponse(
        str(BASE_DIR / "frontend" / "map.html")
    )


print("FloodWatch LK Final API Loaded Successfully!")
print("Regression Model: Loaded")
print("Classification Model: Loaded")
print("Features:", len(features))
