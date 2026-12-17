import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("data/rainfall_sample.csv")

data["date"] = pd.to_datetime(data["date"])

fig, axes = plt.subplots(2, 1, figsize=(11, 8))

# Rainfall Chart
axes[0].bar(data["date"], data["rainfall_mm"])
axes[0].set_title("Daily Rainfall Analysis - Kelani River")
axes[0].set_ylabel("Rainfall (mm)")
axes[0].grid(axis="y")

# River Discharge Chart
axes[1].plot(
    data["date"],
    data["river_discharge"],
    marker="o"
)

axes[1].set_title("Daily River Discharge Analysis")
axes[1].set_ylabel("Discharge (m3/s)")
axes[1].set_xlabel("Date")
axes[1].grid(True)

fig.autofmt_xdate()
plt.tight_layout()

plt.savefig("docs/rainfall_analysis.png", dpi=150)

plt.close()

print("================================")
print("FLOODWATCH LK")
print("Rainfall Graph Created Successfully!")
print("Saved: docs/rainfall_analysis.png")
print("================================")
