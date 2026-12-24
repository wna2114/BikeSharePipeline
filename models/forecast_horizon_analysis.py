
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]

GB_PATH = BASE_DIR / "models" / "gradient_boosting_24h_predictions.csv"
CHRONOS_PATH = BASE_DIR / "models" / "chronos_predictions.csv"

FIGURE_DIR = BASE_DIR / "reports" / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# Load predictions
print("Loading prediction files...")

gb = pd.read_csv(GB_PATH)
chronos = pd.read_csv(CHRONOS_PATH)

# Keep only Chronos predictions.
# Actual values will come from the GB file.
chronos = chronos[
    ["start_station_id", "hour", "prediction"]
]

# Convert timestamps
gb["hour"] = pd.to_datetime(gb["hour"])
chronos["hour"] = pd.to_datetime(chronos["hour"])

# Merge predictions
comparison = gb.merge(
    chronos,
    on=["start_station_id", "hour"],
    suffixes=("_gb", "_chronos")
)

print("Matched predictions:", len(comparison))

if len(comparison) == 0:
    raise ValueError("No matching predictions found. Check station IDs and timestamps.")

# Sort by station and time
comparison = comparison.sort_values(
    ["start_station_id", "hour"]
).reset_index(drop=True)

# Assign forecast horizon (1 to 24)
# Each station's validation sequence is divided into 24-hour blocks.
comparison["row_number"] = (
    comparison.groupby("start_station_id").cumcount()
)

comparison["hour_ahead"] = (
    comparison["row_number"] % 24 + 1
)

# Calculate absolute prediction errors
comparison["gb_error"] = (
    comparison["actual"] - comparison["prediction_gb"]
).abs()

comparison["chronos_error"] = (
    comparison["actual"] - comparison["prediction_chronos"]
).abs()

# Calculate MAE for each forecast horizon
horizon_results = (
    comparison.groupby("hour_ahead")
    .agg(
        gb_mae=("gb_error", "mean"),
        chronos_mae=("chronos_error", "mean")
    )
    .reset_index()
)

print("\nFORECAST HORIZON RESULTS")
print(horizon_results.to_string(index=False))

# Save results
results_path = FIGURE_DIR / "forecast_horizon_results.csv"
horizon_results.to_csv(results_path, index=False)

# Plot forecast horizon comparison
plt.figure(figsize=(10, 6))

plt.plot(
    horizon_results["hour_ahead"],
    horizon_results["gb_mae"],
    marker="o",
    label="Gradient Boosting"
)

plt.plot(
    horizon_results["hour_ahead"],
    horizon_results["chronos_mae"],
    marker="o",
    label="Chronos-2"
)

plt.xlabel("Forecast Horizon (Hours Ahead)")
plt.ylabel("Mean Absolute Error (MAE)")
plt.title("Forecast Accuracy by Prediction Horizon")
plt.xticks(range(1, 25))
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

# Save plot
plot_path = FIGURE_DIR / "forecast_horizon_comparison.png"
plt.savefig(plot_path, dpi=300)
plt.show()

print("\nSaved results to:", results_path)
print("Saved plot to:", plot_path)
