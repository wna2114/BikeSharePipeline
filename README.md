# Toronto Bike Share Demand Forecasting Pipeline

A forecasting pipeline that predicts hourly bike-share demand across 10 Toronto Bike Share stations using PySpark, Scikit-learn, and Amazon Chronos-2!

**Final test result: Chronos-2 achieved 37.82% lower MAE than Gradient Boosting on unseen 2025 data.**

---

## Project Overview

Bike-share demand fluctuates throughout the day, week, and year. Predicting station-level demand can help bike-share operators make better decisions about how many bikes should be available at a station.

This project builds a forecasting pipeline using Toronto Bike Share ridership data from 2023–2025. It processes over 20 million trip records, transforms trip-level data into hourly demand time series, engineers temporal features, and compares traditional machine learning against a pretrained time-series foundation model.

The project evaluates two forecasting approaches:

- **Gradient Boosting:** A supervised machine learning model trained on historical demand and engineered features.
- **Chronos-2:** Amazon's pretrained time-series foundation model, used to forecast demand from historical observations.

The final evaluation uses 2025 as an untouched test year.

## Results

### Final 2025 Test Performance

| Metric | Gradient Boosting | Chronos-2 |
|---|---:|---:|
| MAE | 2.9450 | **1.8313** |
| RMSE | 4.5717 | **3.0511** |
| sMAPE | 100.47% | **94.72%** |

Chronos-2 achieved:

- **37.82% lower MAE**
- **33.26% lower RMSE**
- **5.75 percentage points lower sMAPE**

Lower values indicate better performance for all three metrics.

These results show that Chronos-2 outperformed the Gradient Boosting model across all evaluated metrics under the project's 24-hour forecasting protocol.

## Dataset

**Source:** Toronto Bike Share ridership data

**Time period:** January 2023 – December 2025

**Total trip records processed:** 20,478,755

**Forecasting scope:** 10 high-demand Toronto Bike Share stations

**Prediction target:** Number of trips starting at each station per hour.

The 10 stations were selected using 2023–2024 ridership data to avoid using the 2025 test period for station selection.

### Data Split

| Dataset | Period | Hourly Observations |
|---|---|---:|
| Training | 2023 | 87,600 |
| Validation | 2024 | 87,840 |
| Testing | 2025 | 87,600 |

A chronological split was used instead of random sampling to reduce the risk of data leakage.

## Technical Pipeline

### 1. Data Engineering and ETL

- Used **PySpark** to process and combine 25 raw CSV files.
- Standardized inconsistent column names and data formats across years.
- Cleaned timestamps and relevant trip fields.
- Converted trip-level records into station-level hourly demand.
- Stored processed datasets in Parquet format.

### 2. Missing Hour Handling

Created a complete station-hour time grid for all 10 selected stations.

Hours without recorded trip starts were assigned a demand value of zero, ensuring continuous time series for forecasting.

### 3. Feature Engineering

Developed temporal and historical demand features, including:

| Feature | Description |
|---|---|
| `hour_of_day` | Hour of the day |
| `day_of_week` | Day of the week |
| `month` | Month of the year |
| `is_weekend` | Weekend indicator |
| `hour_sin`, `hour_cos` | Cyclical hour encodings |
| `day_sin`, `day_cos` | Cyclical weekday encodings |
| `lag_1` | Demand from the previous hour |
| `lag_24` | Demand from the previous day |
| `lag_168` | Demand from the previous week |
| `rolling_mean_24` | Mean demand over the previous 24 hours |

Historical features were constructed using past observations to avoid future information leakage.

### 4. Model Development

**Seasonal Naive Baseline**

Used demand from the same hour in the previous week (`lag_168`) as a baseline forecasting approach.

**Gradient Boosting**

Implemented using Scikit-learn's `HistGradientBoostingRegressor`.

- Trained on 2023 data.
- Validated on 2024 data.
- Used temporal features, historical demand lags, rolling averages, and station identity.
- Evaluated using both rolling one-hour-ahead and recursive 24-hour forecasting.

**Chronos-2**

Integrated Amazon's pretrained Chronos-2 time-series foundation model.

- Used historical station-level demand as model context.
- Generated direct 24-hour forecasts.
- Updated historical context with actual observations after each 24-hour block.
- Evaluated without training the foundation model from scratch.

### 5. Model Evaluation

Both models were evaluated using the same 24-hour forecasting protocol:

1. Generate forecasts for the next 24 hours.
2. Compare predictions against actual station-level demand.
3. Update historical context with actual observations after the forecast block.
4. Repeat across the evaluation period.

Evaluation metrics:

- **MAE (Mean Absolute Error):** Average absolute difference between predictions and actual demand.
- **RMSE (Root Mean Squared Error):** Penalizes larger prediction errors more heavily.
- **sMAPE (Symmetric Mean Absolute Percentage Error):** Measures relative prediction error.

sMAPE is interpreted cautiously because zero-demand and low-demand hours can make percentage-based metrics sensitive.

## Key Findings

Chronos-2 outperformed Gradient Boosting on the unseen 2025 test set.

The comparison demonstrated the value of evaluating pretrained time-series foundation models against traditional machine learning approaches using chronological data splits and multi-step forecasting.

The results also highlight the importance of testing recursive forecasting strategies, where prediction errors can accumulate as earlier predictions become inputs to later forecasts.

## Technologies Used

- **Programming:** Python
- **Data Engineering:** PySpark, Pandas, NumPy, Parquet
- **Machine Learning:** Scikit-learn
- **Time-Series Forecasting:** Amazon Chronos-2, PyTorch
- **Visualization:** Matplotlib
- **Development Tools:** PyCharm, Git, GitHub

## Project Structure
** for the sake of space, data was not uploaded to this repository but can be found here: https://open.toronto.ca/dataset/bike-share-toronto-ridership-data/

```text
BikeSharePipeline/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── src/
│   ├── etl/
│   │   └── load_data.py
│   │
│   └── features/
│       ├── explore_data.py
│       ├── aggregate_hourly.py
│       ├── missing_hours.py
│       ├── feature_engineering.py
│       └── split_data.py
│
├── models/
│   ├── baseline.py
│   ├── gradient_boosting.py
│   ├── gradient_boosting_24h.py
│   ├── chronos_forecast.py
│   ├── forecast_horizon_analysis.py
│   ├── evaluate_2025.py
│   └── gradient_boosting.joblib
│
├── reports/
│   └── figures/
│
├── .gitignore
├── requirements.txt
└── README.md
```


**GitHub:** [wna2114](https://github.com/wna2114)

