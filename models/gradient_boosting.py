
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Your split datasets are currently saved here
DATA_DIR = PROJECT_ROOT / "src" / "features" / "data" / "processed"

TRAIN_PATH = DATA_DIR / "train"
VALIDATION_PATH = DATA_DIR / "validation"

# Features used to make predictions
numeric_features = [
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
    "rolling_mean_24"
]

categorical_features = ["start_station_id"]

feature_columns = numeric_features + categorical_features

# Load the datasets
print("Loading datasets...")

train = pd.read_parquet(TRAIN_PATH)
validation = pd.read_parquet(VALIDATION_PATH)

# Remove rows with missing features
train = train.dropna(subset=feature_columns + ["trip_count"])
validation = validation.dropna(subset=feature_columns + ["trip_count"])

# Treat station IDs as categories, not numerical quantities
train["start_station_id"] = train["start_station_id"].astype(str)
validation["start_station_id"] = validation["start_station_id"].astype(str)

# Separate features and target
X_train = train[feature_columns]
y_train = train["trip_count"]

X_validation = validation[feature_columns]
y_validation = validation["trip_count"]

# Encode station IDs
preprocessor = ColumnTransformer(
    transformers=[
        (
            "station",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ],
    remainder="passthrough"
)

# Create the model
model = Pipeline([
    ("preprocessor", preprocessor),
    (
        "regressor",
        HistGradientBoostingRegressor(
            max_iter=150,
            learning_rate=0.1,
            max_leaf_nodes=31,
            random_state=42
        )
    )
])

# Train
print("Training Gradient Boosting...")

model.fit(X_train, y_train)

# Predict
print("Making predictions...")

predictions = model.predict(X_validation)
predictions = np.maximum(predictions, 0)

# Evaluate
mae = mean_absolute_error(y_validation, predictions)

rmse = np.sqrt(
    mean_squared_error(y_validation, predictions)
)

denominator = np.abs(y_validation.to_numpy()) + np.abs(predictions)

smape_values = np.divide(
    200 * np.abs(y_validation.to_numpy() - predictions),
    denominator,
    out=np.zeros_like(denominator, dtype=float),
    where=denominator != 0
)

smape = np.mean(smape_values)

# Display results
print("\nGRADIENT BOOSTING RESULTS")
print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"sMAPE: {smape:.4f}%")

print("\nDATASET INFORMATION")
print("Training rows:", len(train))
print("Validation predictions:", len(predictions))

# Save the trained model
model_path = PROJECT_ROOT / "models" / "gradient_boosting.joblib"

joblib.dump(model, model_path)

print("\nModel saved to:", model_path)
