
import os

os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["PATH"] = r"C:\hadoop\bin" + os.pathsep + os.environ["PATH"]
os.environ["JAVA_HOME"] = (
    r"C:\Program Files\Eclipse Adoptium\jdk-21.0.13.10002-hotspot"
)

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# 1. Start Spark
spark = (
    SparkSession.builder
    .appName("BikeShareFillMissingHours")
    .master("local[2]")
    .config("spark.sql.shuffle.partitions", "8")
    .getOrCreate()
)

# 2. Load hourly demand data
hourly_demand = spark.read.parquet(
    "C:/Users/wania/Desktop/BikeSharePipeline/data/processed/hourly_demand"
)

# 3. Load cleaned trips to retrieve our selected stations
trips = spark.read.parquet(
    "C:/Users/wania/Desktop/BikeSharePipeline/data/processed/trips"
)


# 4. Get the 10 selected stations
training_trips = trips.filter(
    F.year("start_time").isin(2023, 2024)
)

stations = (
    training_trips
    .filter(F.col("start_station_id").isNotNull())
    .groupBy("start_station_id", "start_station_name")
    .count()
    .orderBy(F.desc("count"))
    .limit(10)
    .select("start_station_id", "start_station_name")
)

# 5. Generate every hour in our three-year period
hours = spark.sql("""
    SELECT explode(
        sequence(
            TIMESTAMP '2023-01-01 00:00:00',
            TIMESTAMP '2025-12-31 23:00:00',
            INTERVAL 1 HOUR
        )
    ) AS hour
""")


# 6. Create every possible station-hour combination
complete_timeline = stations.crossJoin(hours)

print("Expected complete records:", complete_timeline.count())


# 7. Attach actual trip counts to the complete timeline
complete_demand = complete_timeline.join(
    hourly_demand.select(
        "start_station_id",
        "hour",
        "trip_count"
    ),
    on=["start_station_id", "hour"],
    how="left"
)


# 8. Replace missing trip counts with zero
complete_demand = complete_demand.withColumn(
    "trip_count",
    F.coalesce(F.col("trip_count"), F.lit(0))
)

# 9. Sort the dataset
complete_demand = complete_demand.orderBy(
    "start_station_id", "hour"
)

# 10. Save the completed dataset
complete_demand.write.mode("overwrite").parquet(
    "C:/Users/wania/Desktop/BikeSharePipeline/data/processed/complete_hourly_demand"
)

# 11. Inspect the results
print("Complete hourly records:", complete_demand.count())

complete_demand.show(20, truncate=False)

# 12. Validate the completed dataset

print("\nVALIDATION")

# Records per station
complete_demand.groupBy(
    "start_station_id"
).count().orderBy(
    "start_station_id"
).show()

# Check for missing or negative trip counts
complete_demand.select(
    F.sum(
        F.when(F.col("trip_count").isNull(), 1).otherwise(0)
    ).alias("null_counts"),

    F.sum(
        F.when(F.col("trip_count") < 0, 1).otherwise(0)
    ).alias("negative_counts"),

    F.sum(
        F.when(F.col("trip_count") == 0, 1).otherwise(0)
    ).alias("zero_trip_hours")
).show()


spark.stop()
