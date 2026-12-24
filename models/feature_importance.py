
from pathlib import Path

import joblib
import pandas as pd
import numpy as np

from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "src" / "features" / "data" / "processed"

MODEL_PATH = PROJECT_ROOT / "models" / "gradient_boosting.joblib"

# Load model and validation data
print("Loading trained model...")
model = joblib.load(MODEL_PATH)

print("Loading validation data...")
validation = pd.read_parquet(DATA_DIR / "validation")

# Select our three key predictors
features = [
    "hour_of_day",
    "start_station_id",
    "lag_168"
]

# Remove missing values
validation = validation.dropna(subset=features + ["trip_count"])

# Make sure station IDs have the same format as training
validation["start_station_id"] = (
    validation["start_station_id"].astype(str)
)

X_validation = validation[features]
y_validation = validation["trip_count"]

# Calculate original MAE
original_predictions = model.predict(
    validation[
        [
            "hour_of_day",
            "day_of_week",
            "month",
            "day_of_year",
            "is_weekend",
            "hour_sin",
            "hour_cos",
            "day_sin",
            "day_cos",
            "lag_1",
            "lag_24",
            "lag_168",
            "rolling_mean_24",
            "start_station_id"
        ]
    ]
)

original_mae = mean_absolute_error(
    y_validation,
    original_predictions
)

print(f"\nOriginal MAE: {original_mae:.4f}")

# Permutation importance
print("\nCalculating permutation importance...")

importance = permutation_importance(
    model,
    validation[
        [
            "hour_of_day",
            "day_of_week",
            "month",
            "day_of_year",
            "is_weekend",
            "hour_sin",
            "hour_cos",
            "day_sin",
            "day_cos",
            "lag_1",
            "lag_24",
            "lag_168",
            "rolling_mean_24",
            "start_station_id"
        ]
    ],
    y_validation,
    scoring="neg_mean_absolute_error",
    n_repeats=5,
    random_state=42,
    n_jobs=-1
)

# Display results for our selected features
all_features = [
    "hour_of_day",
    "day_of_week",
    "month",
    "day_of_year",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "lag_1",
    "lag_24",
    "lag_168",
    "rolling_mean_24",
    "start_station_id"
]

results = pd.DataFrame({
    "feature": all_features,
    "importance": importance.importances_mean,
    "std": importance.importances_std
})

results = results[
    results["feature"].isin(features)
].sort_values(
    by="importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE RESULTS")
print(results.to_string(index=False))

# Save results
results.to_csv(
    PROJECT_ROOT / "models" / "feature_importance.csv",
    index=False
)

print("\nResults saved to models/feature_importance.csv")


import matplotlib.pyplot as plt

# Create output directory
figures_dir = PROJECT_ROOT / "reports" / "figures"
figures_dir.mkdir(parents=True, exist_ok=True)

# Plot feature importance
plot_data = results.sort_values(
    by="importance",
    ascending=True
)

plt.figure(figsize=(9, 5))

plt.barh(
    plot_data["feature"],
    plot_data["importance"]
)

plt.xlabel("Increase in MAE after shuffling")
plt.ylabel("Feature")
plt.title("Permutation Feature Importance - Gradient Boosting")

plt.tight_layout()

# Save chart
plt.savefig(
    figures_dir / "feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Chart saved to reports/figures/feature_importance.png")
