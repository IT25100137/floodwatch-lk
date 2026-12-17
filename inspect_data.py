import pandas as pd

files = {
    "RIVER DISCHARGE DATA": "data/river_discharge_real.csv",
    "WEATHER AND RAINFALL DATA": "data/weather_real.csv"
}

for title, file_path in files.items():

    print("\n======================================")
    print(title)
    print("======================================")

    df = pd.read_csv(file_path)

    print("\nTotal Rows:", len(df))
    print("Total Columns:", len(df.columns))

    print("\nColumn Names:")
    print(list(df.columns))

    print("\nFirst 5 Records:")
    print(df.head().to_string(index=False))

    print("\nData Types:")
    print(df.dtypes)

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\n======================================")

