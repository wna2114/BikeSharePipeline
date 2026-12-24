
from pathlib import Path

import pandas as pd
import numpy as np
from chronos import Chronos2Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "src" / "features" / "data" / "processed"

print("Loading datasets...")

train = pd.read_parquet(DATA_DIR / "train")
validation = pd.read_parquet(DATA_DIR / "validation")

# Prepare training history.
context = train[
    ["start_station_id", "hour", "trip_count"]
].copy()

context = context.rename(columns={
    "start_station_id": "item_id",
    "hour": "timestamp",
    "trip_count": "target"
})

context["item_id"] = context["item_id"].astype(str)
context = context.sort_values(["item_id", "timestamp"])

# Prepare validation data.
validation = validation[
    ["start_station_id", "hour", "trip_count"]
].copy()

validation["start_station_id"] = (
    validation["start_station_id"].astype(str)
)

validation = validation.sort_values(
    ["start_station_id", "hour"]
)

# Separate each station's timeline.
station_groups = {
    station: group.reset_index(drop=True)
    for station, group in validation.groupby("start_station_id")
}

station_lengths = {
    len(group) for group in station_groups.values()
}

if len(station_lengths) != 1:
    raise ValueError("Stations do not have equal validation lengths.")

hours_per_station = station_lengths.pop()

if hours_per_station % 24 != 0:
    raise ValueError("Validation length must be divisible by 24.")

# Load Chronos-2.
print("\nLoading Chronos-2...")

pipeline = Chronos2Pipeline.from_pretrained(
    "amazon/chronos-2",
    device_map="cpu"
)

all_predictions = []

number_of_batches = hours_per_station // 24

print("\nStarting full-year forecasting...")
print("Forecast batches:", number_of_batches)

for batch_number, offset in enumerate(
    range(0, hours_per_station, 24), start=1
):

    # Get the next 24 actual hours for every station.
    actual_block = pd.concat([
        group.iloc[offset:offset + 24]
        for group in station_groups.values()
    ])

    # Generate forecasts using history available so far.
    forecasts = pipeline.predict_df(
        context,
        prediction_length=24,
        quantile_levels=[0.5],
        id_column="item_id",
        timestamp_column="timestamp",
        target="target",
        batch_size=32
    )

    forecasts = forecasts.rename(columns={
        "item_id": "start_station_id",
        "timestamp": "hour",
        "predictions": "prediction"
    })

    # Match predictions to actual demand.
    actual_block = actual_block.rename(columns={
        "trip_count": "actual"
    })

    results = forecasts.merge(
        actual_block,
        on=["start_station_id", "hour"],
        how="inner"
    )

    if len(results) != len(actual_block):
        raise ValueError(
            f"Batch {batch_number}: prediction mismatch."
        )

    results["prediction"] = results["prediction"].clip(lower=0)

    all_predictions.append(results)

    # Update history with actual demand after this forecast block.
    new_context = actual_block.rename(columns={
        "start_station_id": "item_id",
        "hour": "timestamp",
        "actual": "target"
    })

    context = pd.concat(
        [context, new_context],
        ignore_index=True
    )

    # Keep the latest 8192 observations per station.
    context = (
        context.sort_values(["item_id", "timestamp"])
        .groupby("item_id", group_keys=False)
        .tail(8192)
        .reset_index(drop=True)
    )

    if batch_number % 10 == 0:
        completed = batch_number / number_of_batches * 100
        print(
            f"Completed {batch_number}/{number_of_batches} "
            f"batches ({completed:.1f}%)"
        )

# Combine all predictions.
final_results = pd.concat(
    all_predictions,
    ignore_index=True
)

# Calculate evaluation metrics.
actual_values = final_results["actual"].to_numpy()
predicted_values = final_results["prediction"].to_numpy()

mae = np.mean(np.abs(actual_values - predicted_values))

rmse = np.sqrt(
    np.mean((actual_values - predicted_values) ** 2)
)

denominator = np.abs(actual_values) + np.abs(predicted_values)

smape_values = np.divide(
    2 * np.abs(actual_values - predicted_values),
    denominator,
    out=np.zeros_like(denominator, dtype=float),
    where=denominator != 0
)

smape = np.mean(smape_values) * 100

# Save predictions.
output_path = PROJECT_ROOT / "models" / "chronos_predictions.csv"
final_results.to_csv(output_path, index=False)

print("\nCHRONOS-2 FULL VALIDATION RESULTS")
print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"sMAPE: {smape:.4f}%")

print("\nDATASET INFORMATION")
print("Total predictions:", len(final_results))
print("Stations:", final_results["start_station_id"].nunique())
print("Forecast batches:", number_of_batches)

print("\nPredictions saved to:", output_path)
