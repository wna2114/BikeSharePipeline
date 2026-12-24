
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
FILE_PATH = BASE_DIR / "models" / "2025_predictions.csv"

df = pd.read_csv(FILE_PATH)

# Verify data
print("Total predictions:", len(df))
print("Missing values:")
print(df.isnull().sum())

# Actual demand
actual = df["actual"].to_numpy()

# Calculate metrics
def calculate_metrics(actual, predictions):
    mae = np.mean(np.abs(actual - predictions))
    rmse = np.sqrt(np.mean((actual - predictions) ** 2))

    denominator = np.abs(actual) + np.abs(predictions)

    smape_values = np.zeros_like(denominator, dtype=float)

    np.divide(
        200 * np.abs(actual - predictions),
        denominator,
        out=smape_values,
        where=denominator != 0
    )

    smape = np.mean(smape_values)

    return mae, rmse, smape


# Gradient Boosting
gb_mae, gb_rmse, gb_smape = calculate_metrics(
    actual,
    df["prediction_gb"].to_numpy()
)

# Chronos-2
chronos_mae, chronos_rmse, chronos_smape = calculate_metrics(
    actual,
    df["prediction_chronos"].to_numpy()
)

# Display results
print("\n" + "=" * 45)
print("FINAL 2025 TEST RESULTS")
print("=" * 45)

print("\nGradient Boosting:")
print(f"MAE:   {gb_mae:.4f}")
print(f"RMSE:  {gb_rmse:.4f}")
print(f"sMAPE: {gb_smape:.4f}%")

print("\nChronos-2:")
print(f"MAE:   {chronos_mae:.4f}")
print(f"RMSE:  {chronos_rmse:.4f}")
print(f"sMAPE: {chronos_smape:.4f}%")

print("\nChronos-2 improvement:")

print(
    f"MAE: "
    f"{((gb_mae - chronos_mae) / gb_mae) * 100:.2f}%"
)

print(
    f"RMSE: "
    f"{((gb_rmse - chronos_rmse) / gb_rmse) * 100:.2f}%"
)
