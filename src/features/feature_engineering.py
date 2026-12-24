
import os

os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["PATH"] = r"C:\hadoop\bin" + os.pathsep + os.environ["PATH"]
os.environ["JAVA_HOME"] = (
    r"C:\Program Files\Eclipse Adoptium\jdk-21.0.13.10002-hotspot"
)

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window


# 1. Start Spark
spark = (
    SparkSession.builder
    .appName("BikeShareFeatureEngineering")
    .master("local[2]")
    .config("spark.sql.shuffle.partitions", "8")
    .getOrCreate()
)

# 2. Load complete hourly demand
data = spark.read.parquet(
    "C:/Users/wania/Desktop/BikeSharePipeline/data/processed/complete_hourly_demand"
)

# 3. Create time-based features
data = (
    data
    .withColumn("hour_of_day", F.hour("hour"))
    .withColumn("day_of_week", (F.dayofweek("hour") + 5) % 7)
    .withColumn("month", F.month("hour"))
    .withColumn("day_of_year", F.dayofyear("hour"))
    .withColumn(
        "is_weekend",
        F.when(F.dayofweek("hour").isin(1, 7), 1).otherwise(0)
    )
)

# 4. Create cyclical time features
# These help the model understand that hour 23
# is close to hour 0, rather than far away.

data = (
    data
    .withColumn(
        "hour_sin",
        F.sin(2 * 3.141592653589793 * F.col("hour_of_day") / 24)
    )
    .withColumn(
        "hour_cos",
        F.cos(2 * 3.141592653589793 * F.col("hour_of_day") / 24)
    )
    .withColumn(
        "day_sin",
        F.sin(2 * 3.141592653589793 * F.col("day_of_week") / 7)
    )
    .withColumn(
        "day_cos",
        F.cos(2 * 3.141592653589793 * F.col("day_of_week") / 7)
    )
)

# 5. Define a separate time window for each station
window = (
    Window
    .partitionBy("start_station_id")
    .orderBy("hour")
)

# 6. Create lag features
data = (
    data
    .withColumn("lag_1", F.lag("trip_count", 1).over(window))
    .withColumn("lag_24", F.lag("trip_count", 24).over(window))
    .withColumn("lag_168", F.lag("trip_count", 168).over(window))
)

# 7. Calculate the average demand over the PREVIOUS 24 hours
rolling_window = window.rowsBetween(-24, -1)

data = (
    data
    .withColumn(
        "rolling_mean_24",
        F.when(
            F.count("trip_count").over(rolling_window) == 24,
            F.avg("trip_count").over(rolling_window)
        )
    )
)

# 8. Save engineered features
output_path = (
    "C:/Users/wania/Desktop/BikeSharePipeline/"
    "data/processed/engineered_features"
)

data.write.mode("overwrite").parquet(output_path)

# 9. Inspect results
print("Feature engineering completed!")
print("Total records:", data.count())

data.select(
    "start_station_id",
    "hour",
    "trip_count",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "lag_1",
    "lag_24",
    "lag_168",
    "rolling_mean_24"
).show(20, truncate=False)

spark.stop()
