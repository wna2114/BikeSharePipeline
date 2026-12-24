
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# --------------------------------------------------
# 1. Paths and model
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "src" / "features" / "data" / "processed"
MODEL_PATH = PROJECT_ROOT / "models" / "gradient_boosting.joblib"

print("Loading Gradient Boosting model...")

model = joblib.load(MODEL_PATH)

print("Loading datasets...")

train = pd.read_parquet(DATA_DIR / "train")
validation = pd.read_parquet(DATA_DIR / "validation")

train["start_station_id"] = train["start_station_id"].astype(str)
validation["start_station_id"] = validation["start_station_id"].astype(str)

train = train.sort_values(["start_station_id", "hour"])
validation = validation.sort_values(["start_station_id", "hour"])


# --------------------------------------------------
# 2. Store historical demand for each station
# --------------------------------------------------

histories = {
    station: group["trip_count"].astype(float).tolist()
    for station, group in train.groupby("start_station_id")
}

station_groups = {
    station: group.reset_index(drop=True)
    for station, group in validation.groupby("start_station_id")
}

stations = sorted(station_groups.keys())

if set(stations) != set(histories.keys()):
    raise ValueError("Training and validation stations do not match.")

lengths = {len(group) for group in station_groups.values()}

if len(lengths) != 1:
    raise ValueError("Stations have unequal validation lengths.")

hours_per_station = lengths.pop()

if hours_per_station % 24 != 0:
    raise ValueError("Validation data must contain complete 24-hour blocks.")

number_of_batches = hours_per_station // 24

print("\nDATASET INFORMATION")
print("Stations:", len(stations))
print("Hours per station:", hours_per_station)
print("24-hour forecast batches:", number_of_batches)


# --------------------------------------------------
# 3. Feature generation
# --------------------------------------------------

def create_features(station, timestamp, history):
    """Create the same features used during model training."""

    timestamp = pd.Timestamp(timestamp)

    hour_of_day = timestamp.hour
    day_of_week = timestamp.day_of_week

    return {
        "start_station_id": station,

        "hour_of_day": hour_of_day,
        "day_of_week": day_of_week,
        "month": timestamp.month,
        "day_of_year": timestamp.day_of_year,
        "is_weekend": int(day_of_week >= 5),

        "hour_sin": np.sin(2 * np.pi * hour_of_day / 24),
        "hour_cos": np.cos(2 * np.pi * hour_of_day / 24),

        "day_sin": np.sin(2 * np.pi * day_of_week / 7),
        "day_cos": np.cos(2 * np.pi * day_of_week / 7),

        "lag_1": history[-1],
        "lag_24": history[-24],
        "lag_168": history[-168],

        "rolling_mean_24": np.mean(history[-24:])
    }


# --------------------------------------------------
# 4. Recursive 24-hour forecasting
# --------------------------------------------------

all_predictions = []

print("\nStarting 24-hour recursive forecasting...")

for batch_number, offset in enumerate(
    range(0, hours_per_station, 24), start=1
):

    # Temporary histories contain predictions made
    # during the current 24-hour forecast.
    working_histories = {
        station: histories[station].copy()
        for station in stations
    }

    actual_blocks = {
        station: station_groups[station].iloc[offset:offset + 24]
        for station in stations
    }

    # Predict one hour at a time for all stations.
    for step in range(24):

        feature_rows = []

        for station in stations:
            actual_row = actual_blocks[station].iloc[step]

            features = create_features(
                station,
                actual_row["hour"],
                working_histories[station]
            )

            feature_rows.append(features)

        # Predict the current hour for all 10 stations.
        X = pd.DataFrame(feature_rows)

        batch_predictions = model.predict(X)

        # Feed predictions back into temporary histories.
        for i, station in enumerate(stations):

            prediction = max(0.0, float(batch_predictions[i]))

            working_histories[station].append(prediction)

            actual_row = actual_blocks[station].iloc[step]

            all_predictions.append({
                "start_station_id": station,
                "hour": actual_row["hour"],
                "actual": float(actual_row["trip_count"]),
                "prediction": prediction
            })

    # Only after all 24 predictions are completed
    # do we reveal the actual demand to the model.
    for station in stations:
        actual_values = (
            actual_blocks[station]["trip_count"].astype(float).tolist()
        )

        histories[station].extend(actual_values)

    if batch_number % 10 == 0:
        progress = batch_number / number_of_batches * 100

        print(
            f"Completed {batch_number}/{number_of_batches} "
            f"batches ({progress:.1f}%)"
        )


# --------------------------------------------------
# 5. Calculate evaluation metrics
# --------------------------------------------------

results = pd.DataFrame(all_predictions)


def calculate_metrics(actual, predicted):

    mae = np.mean(np.abs(actual - predicted))

    rmse = np.sqrt(np.mean((actual - predicted) ** 2))

    denominator = np.abs(actual) + np.abs(predicted)

    smape_values = np.divide(
        2 * np.abs(actual - predicted),
        denominator,
        out=np.zeros_like(denominator, dtype=float),
        where=denominator != 0
    )

    smape = np.mean(smape_values) * 100

    return mae, rmse, smape


actual = results["actual"].to_numpy()
predicted = results["prediction"].to_numpy()

mae, rmse, smape = calculate_metrics(actual, predicted)


# --------------------------------------------------
# 6. Save predictions
# --------------------------------------------------

output_path = PROJECT_ROOT / "models" / "gradient_boosting_24h_predictions.csv"

results.to_csv(output_path, index=False)


# --------------------------------------------------
# 7. Compare with Chronos on identical timestamps
# --------------------------------------------------

chronos_path = PROJECT_ROOT / "models" / "chronos_predictions.csv"

print("\nGRADIENT BOOSTING — 24-HOUR RESULTS")
print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"sMAPE: {smape:.4f}%")

if chronos_path.exists():

    chronos = pd.read_csv(chronos_path, parse_dates=["hour"])

    chronos["start_station_id"] = (
        chronos["start_station_id"].astype(str)
    )

    comparison = results.merge(
        chronos[
            ["start_station_id", "hour", "prediction"]
        ],
        on=["start_station_id", "hour"],
        how="inner",
        suffixes=("_gb", "_chronos")
    )

    if len(comparison) != len(results):
        raise ValueError("Chronos and Gradient Boosting timestamps do not match.")

    common_actual = comparison["actual"].to_numpy()

    gb_predictions = comparison["prediction_gb"].to_numpy()
    chronos_predictions = comparison["prediction_chronos"].to_numpy()

    gb_metrics = calculate_metrics(common_actual, gb_predictions)
    chronos_metrics = calculate_metrics(common_actual, chronos_predictions)

    print("\nFAIR MODEL COMPARISON")
    print(f"{'MODEL':<22} {'MAE':>10} {'RMSE':>10} {'sMAPE':>12}")

    print(
        f"{'Gradient Boosting':<22} "
        f"{gb_metrics[0]:>10.4f} "
        f"{gb_metrics[1]:>10.4f} "
        f"{gb_metrics[2]:>11.4f}%"
    )

    print(
        f"{'Chronos-2':<22} "
        f"{chronos_metrics[0]:>10.4f} "
        f"{chronos_metrics[1]:>10.4f} "
        f"{chronos_metrics[2]:>11.4f}%"
    )

    print("\nMatched predictions:", len(comparison))

else:
    print("\nChronos predictions file not found.")

print("\nPredictions saved to:", output_path)
print("Total predictions:", len(results))
print("Process completed!")
