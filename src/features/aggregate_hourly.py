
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
    .appName("BikeShareHourlyAggregation")
    .master("local[2]")
    .config("spark.sql.shuffle.partitions", "8")
    .getOrCreate()
)

# 2. Load cleaned trip data
trips = spark.read.parquet(
    "C:/Users/wania/Desktop/BikeSharePipeline/data/processed/trips"
)

# 3. Select the 10 busiest stations using 2023–2024 only
training_trips = trips.filter(
    F.year("start_time").isin(2023, 2024)
)

top_stations = (
    training_trips
    .filter(F.col("start_station_id").isNotNull())
    .groupBy("start_station_id", "start_station_name")
    .count()
    .orderBy(F.desc("count"))
    .limit(10)
)

# 4. Keep trips from our selected stations
selected_trips = trips.join(
    top_stations.select("start_station_id"),
    on="start_station_id",
    how="inner"
)

# 5. Round each start time down to the beginning of its hour
hourly_trips = selected_trips.withColumn(
    "hour",
    F.date_trunc("hour", F.col("start_time"))
)

# 6. Count trips for each station and hour
hourly_demand = (
    hourly_trips
    .groupBy("start_station_id", "start_station_name", "hour")
    .agg(F.count("*").alias("trip_count"))
    .orderBy("start_station_id", "hour")
)

# 7. Save the aggregated dataset
hourly_demand.write.mode("overwrite").parquet(
    "C:/Users/wania/Desktop/BikeSharePipeline/data/processed/hourly_demand"
)

# 8. Inspect the results
print("Hourly demand records:", hourly_demand.count())

hourly_demand.show(20, truncate=False)

spark.stop()
