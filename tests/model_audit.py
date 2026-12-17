from pathlib import Path
import pandas as pd
import joblib

print("=" * 55)
print("          FLOODWATCH LK")
print("          MODEL VALIDATION")
print("=" * 55)

files = [
    "data/kelani_research_dataset.csv",
    "data/kelani_ml_dataset.csv",
    "docs/model_metrics.csv",
    "docs/final_model_comparison.csv",
    "docs/test_predictions.csv",
    "docs/improved_predictions.csv"
]

print("\n1. DATASET INSPECTION")

for filename in files:

    path = Path(filename)

    print("\nFile:", filename)

    if not path.exists():
        print("File not found")
        continue

    df = pd.read_csv(path)

    print("Rows:", len(df))
    print("Columns:", len(df.columns))
    print("Column Names:", list(df.columns))

    if "date" in df.columns:
        print("First Date:", df["date"].iloc[0])
        print("Last Date:", df["date"].iloc[-1])

    print("Missing Values:", df.isnull().sum().sum())

print("\n2. MODEL INSPECTION")

model_path = Path("models/kelani_change_model.joblib")

if model_path.exists():

    saved = joblib.load(model_path)

    print("Model File: Found")

    if isinstance(saved, dict):

        model = saved.get("model")
        features = saved.get("features", [])

        print("Model Type:", type(model).__name__)
        print("Total Features:", len(features))
        print("Features:", features)

        suspicious = [
            feature for feature in features
            if "target" in feature.lower()
            or "next_day" in feature.lower()
        ]

        if suspicious:
            print("WARNING: Review possible target leakage:")
            print(suspicious)
        else:
            print("No obvious target columns in feature list.")

    else:
        print("Saved object type:", type(saved).__name__)

else:
    print("Model file not found!")

print("\n3. MODEL PERFORMANCE")

metrics_path = Path("docs/final_model_comparison.csv")

if metrics_path.exists():

    metrics = pd.read_csv(metrics_path)

    print(metrics.to_string(index=False))

print("\n4. VALIDATION REMINDER")

print("Check chronological train/test separation.")
print("Check feature engineering for future information.")
print("Compare predictions against a persistence baseline.")
print("Confirm that historical records are genuine observations.")

print("\n===== MODEL AUDIT COMPLETED =====")
