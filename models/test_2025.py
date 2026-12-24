
import os
from pathlib import Path

# Spark environment settings (not required for pandas,
# but kept consistent with your project setup)
os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["PATH"] = r"C:\hadoop\bin" + os.pathsep + os.environ["PATH"]
os.environ["JAVA_HOME"] = (
    r"C:\Program Files\Eclipse Adoptium\jdk-21.0.13.10002-hotspot"
)

import joblib
import numpy as np
import pandas as pd
from chronos import Chronos2Pipeline


# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

TRAIN_PATH = BASE_DIR / "src/features/data/processed/train"
VALIDATION_PATH = BASE_DIR / "src/features/data/processed/validation"
TEST_PATH = BASE_DIR / "src/features/data/processed/test"

GB_MODEL_PATH = BASE_DIR / "models/gradient_boosting.joblib"

OUTPUT_PATH = BASE_DIR / "models/2025_predictions.csv"

FEATURES = [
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

FORECAST_HORIZON = 24


# ============================================================
# 2. LOAD DATA AND MODEL
# ============================================================

print("Loading historical and test data...")

train = pd.read_parquet(TRAIN_PATH)
validation = pd.read_parquet(VALIDATION_PATH)
test = pd.read_parquet(TEST_PATH)

for df in [train, validation, test]:
    df["hour"] = pd.to_datetime(df["hour"])
    df["start_station_id"] = df["start_station_id"].astype(str)

train = train.sort_values(["start_station_id", "hour"])
validation = validation.sort_values(["start_station_id", "hour"])
test = test.sort_values(["start_station_id", "hour"])

print("Training rows:", len(train))
print("Validation rows:", len(validation))
print("2025 test rows:", len(test))

print("\nLoading Gradient Boosting model...")
gb_model = joblib.load(GB_MODEL_PATH)

print("Loading Chronos-2...")
chronos_pipeline = Chronos2Pipeline.from_pretrained(
    "amazon/chronos-2",
    device_map="cpu"
)


# ============================================================
# 3. PREPARE HISTORICAL DEMAND
# ============================================================

# Use 2023 and 2024 actual demand as historical context.
history_data = pd.concat(
    [train, validation],
    ignore_index=True
).sort_values(["start_station_id", "hour"])

histories = {}

for station_id, group in history_data.groupby("start_station_id"):
    histories[station_id] = group["trip_count"].astype(float).tolist()

# Chronos needs timestamped historical observations.
chronos_history = history_data[
    ["start_station_id", "hour", "trip_count"]
].copy()

chronos_history = chronos_history.rename(
    columns={
        "start_station_id": "item_id",
        "hour": "timestamp",
        "trip_count": "target"
    }
)

chronos_history["item_id"] = chronos_history["item_id"].astype(str)


# ============================================================
# 4. PREPARE 2025 FORECAST BLOCKS
# ============================================================

test = test.sort_values(["hour", "start_station_id"])

test_hours = sorted(test["hour"].unique())

if len(test_hours) % FORECAST_HORIZON != 0:
    raise ValueError(
        "2025 test hours are not divisible into complete 24-hour blocks."
    )

print("\nNumber of forecast blocks:", len(test_hours) // 24)

gb_results = []
chronos_results = []


# ============================================================
# 5. RUN BOTH MODELS
# ============================================================

for block_start in range(0, len(test_hours), FORECAST_HORIZON):

    block_hours = test_hours[
        block_start:block_start + FORECAST_HORIZON
    ]

    block_number = block_start // FORECAST_HORIZON + 1

    print(
        f"\nForecasting block {block_number} "
        f"of {len(test_hours) // 24}..."
    )

    actual_block = test[
        test["hour"].isin(block_hours)
    ].copy()

    working_histories = {
        station: values.copy()
        for station, values in histories.items()
    }

    # --------------------------------------------------------
    # GRADIENT BOOSTING: RECURSIVE 24-HOUR FORECAST
    # --------------------------------------------------------

    for timestamp in block_hours:

        rows = []

        for station_id in sorted(working_histories.keys()):

            history = working_histories[station_id]

            if len(history) < 168:
                raise ValueError(
                    f"Not enough historical data for station {station_id}"
                )

            hour_of_day = timestamp.hour
            day_of_week = timestamp.dayofweek

            row = {
                "start_station_id": station_id,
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

            rows.append(row)

        features = pd.DataFrame(rows)[FEATURES]

        predictions = np.maximum(
            gb_model.predict(features),
            0
        )

        for i, station_id in enumerate(sorted(working_histories.keys())):

            prediction = float(predictions[i])

            working_histories[station_id].append(prediction)

            actual_value = actual_block.loc[
                (actual_block["start_station_id"] == station_id)
                & (actual_block["hour"] == timestamp),
                "trip_count"
            ].iloc[0]

            gb_results.append({
                "start_station_id": station_id,
                "hour": timestamp,
                "actual": float(actual_value),
                "prediction_gb": prediction
            })

    # --------------------------------------------------------
    # CHRONOS-2: DIRECT 24-HOUR FORECAST
    # --------------------------------------------------------

    chronos_predictions = chronos_pipeline.predict_df(
        chronos_history,
        prediction_length=FORECAST_HORIZON,
        quantile_levels=[0.5],
        id_column="item_id",
        timestamp_column="timestamp",
        target="target",
        batch_size=32
    )

    # Chronos predicts the next 24 hours after its context.
    chronos_predictions = chronos_predictions.rename(
        columns={
            "item_id": "start_station_id",
            "timestamp": "hour",
            "predictions": "prediction_chronos"
        }
    )

    chronos_predictions["start_station_id"] = (
        chronos_predictions["start_station_id"].astype(str)
    )

    chronos_predictions["hour"] = pd.to_datetime(
        chronos_predictions["hour"]
    )

    # Keep only the current 24-hour block.
    chronos_predictions = chronos_predictions[
        chronos_predictions["hour"].isin(block_hours)
    ]

    # Match predictions with actual demand.
    chronos_block = chronos_predictions.merge(
        actual_block[
            ["start_station_id", "hour", "trip_count"]
        ],
        on=["start_station_id", "hour"],
        how="inner"
    )

    for _, row in chronos_block.iterrows():

        chronos_results.append({
            "start_station_id": row["start_station_id"],
            "hour": row["hour"],
            "actual": float(row["trip_count"]),
            "prediction_chronos": max(
                0,
                float(row["prediction_chronos"])
            )
        })

    # Update Chronos context with actual demand AFTER
    # the full 24-hour forecast block has finished.
    actual_history = actual_block[
        ["start_station_id", "hour", "trip_count"]
    ].copy()

    actual_history = actual_history.rename(
        columns={
            "start_station_id": "item_id",
            "hour": "timestamp",
            "trip_count": "target"
        }
    )

    chronos_history = pd.concat(
        [chronos_history, actual_history],
        ignore_index=True
    )

    # Keep the latest 8192 observations per station.
    chronos_history = (
        chronos_history
        .sort_values(["item_id", "timestamp"])
        .groupby("item_id")
        .tail(8192)
        .reset_index(drop=True)
    )

    # Update Gradient Boosting history with actual demand
    # only after its 24-hour forecast is complete.
    for station_id, group in actual_block.groupby("start_station_id"):

        actual_values = (
            group.sort_values("hour")["trip_count"]
            .astype(float)
            .tolist()
        )

        histories[station_id].extend(actual_values)


# ============================================================
# 6. CALCULATE FINAL RESULTS
# ============================================================

gb_df = pd.DataFrame(gb_results)
chronos_df = pd.DataFrame(chronos_results)

comparison = gb_df.merge(
    chronos_df,
    on=["start_station_id", "hour", "actual"],
    how="inner"
)

print("\nMatched predictions:", len(comparison))

if len(comparison) != len(test):
    raise ValueError(
        "Prediction count does not match the test set. "
        "Check the Chronos output timestamps and station IDs."
    )


def calculate_metrics(actual, prediction):

    mae = np.mean(np.abs(actual - prediction))

    rmse = np.sqrt(
        np.mean((actual - prediction) ** 2)
    )

    denominator = np.abs(actual) + np.abs(prediction)

    smape = np.mean(
        np.where(
            denominator == 0,
            0,
            200 * np.abs(actual - prediction) / denominator
        )
    )

    return mae, rmse, smape


actual = comparison["actual"].to_numpy()

gb_mae, gb_rmse, gb_smape = calculate_metrics(
    actual,
    comparison["prediction_gb"].to_numpy()
)

chronos_mae, chronos_rmse, chronos_smape = calculate_metrics(
    actual,
    comparison["prediction_chronos"].to_numpy()
)


# ============================================================
# 7. DISPLAY AND SAVE RESULTS
# ============================================================

print("\n" + "=" * 55)
print("2025 TEST RESULTS")
print("=" * 55)

print("\nGradient Boosting:")
print(f"MAE:   {gb_mae:.4f}")
print(f"RMSE:  {gb_rmse:.4f}")
print(f"sMAPE: {gb_smape:.4f}%")

print("\nChronos-2:")
print(f"MAE:   {chronos_mae:.4f}")
print(f"RMSE:  {chronos_rmse:.4f}")
print(f"sMAPE: {chronos_smape:.4f}%")

mae_improvement = (
    (gb_mae - chronos_mae) / gb_mae
) * 100

rmse_improvement = (
    (gb_rmse - chronos_rmse) / gb_rmse
) * 100

print("\nChronos-2 improvement over Gradient Boosting:")
print(f"MAE improvement:  {mae_improvement:.2f}%")
print(f"RMSE improvement: {rmse_improvement:.2f}%")

comparison.to_csv(OUTPUT_PATH, index=False)

print("\nPredictions saved to:", OUTPUT_PATH)
print("\n2025 TESTING COMPLETE!")
