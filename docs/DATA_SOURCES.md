# FLOODWATCH LK
## Data Sources and Documentation

### 1. Weather Data

Source: Open-Meteo Historical Weather API
Repository: https://github.com/dhananjaya-hbc/lanka-data-tracker

Data includes:
- Daily rainfall
- Maximum temperature
- Minimum temperature
- Wind speed
- Humidity

Locations:
- Colombo
- Gampaha
- Kegalle
- Nuwara Eliya
- Ratnapura

### 2. River Discharge Data

Source: Copernicus GloFAS
Accessed through Lanka Data Tracker.

Data includes:
- Date
- River name
- Latitude
- Longitude
- River discharge (m3/s)

IMPORTANT:
These are modelled GloFAS discharge estimates,
not direct measurements from physical river gauges.

### 3. Historical Period

Start Date: 2020-01-01
End Date: 2026-12-15

### 4. Machine Learning Target

Predict next-day river discharge using:
- Previous rainfall
- Previous river discharge
- Seasonal features

### 5. Research Limitations

1. Weather locations are city-level reference points.
2. Rainfall values may not represent the entire river basin.
3. River discharge is modelled data, not gauge observations.
4. Historical predictions do not establish operational flood-warning accuracy.
5. Real-time sensor integration is not yet implemented.

### 6. Future Improvements

- Integrate official Irrigation Department river gauge data.
- Add upstream rainfall monitoring.
- Validate predictions against observed river levels.
- Develop scientifically validated flood-risk thresholds.
- Implement real-time monitoring.

### 7. Attribution

Weather: Open-Meteo
River Discharge: Copernicus GloFAS
Data Aggregation: Lanka Data Tracker

Repository:
https://github.com/dhananjaya-hbc/lanka-data-tracker

Documentation created: 2026-12-17

Project: FloodWatch LK

## Data Licence and Attribution

Weather and river discharge data accessed via Lanka Data Tracker:
https://github.com/dhananjaya-hbc/lanka-data-tracker

Original data provider: Open-Meteo
https://open-meteo.com/

River discharge source: Copernicus GloFAS
https://www.globalfloods.eu/

Data licence: CC BY 4.0
https://creativecommons.org/licenses/by/4.0/

FloodWatch LK filters, combines and transforms the source data
for machine learning research. No official endorsement is implied.
