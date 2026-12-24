from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
import os

os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["PATH"] = r"C:\hadoop\bin" + os.pathsep + os.environ["PATH"]
os.environ["JAVA_HOME"] = r"C:\Program Files\Eclipse Adoptium\jdk-21.0.13.10002-hotspot"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "trips"


spark = (
    SparkSession.builder
    .appName("BikeShareExploration")
    .master("local[2]")
    .config("spark.sql.shuffle.partitions", "8")
    .getOrCreate()
)
try:
    trips = spark.read.parquet(str(DATA_PATH))
    print("\n4. TOP 10 STATIONS (2023–2024 ONLY)")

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

    top_stations.show(10, truncate=False)
    print("\n1. DATE RANGE")
    trips.select(
        F.min("start_time").alias("earliest_trip"),
        F.max("start_time").alias("latest_trip")
    ).show(truncate=False)

    print("\n2. ESTIMATED DISTINCT TRIP IDS")

    total_trips = trips.count()

    estimated_unique = trips.agg(
        F.approx_count_distinct("trip_id").alias("unique_ids")
    ).first()["unique_ids"]

    print("Total trips:", total_trips)
    print("Estimated unique IDs:", estimated_unique)
    print("Estimated duplicate IDs:", total_trips - estimated_unique)

    print("\n3. TOP 10 BUSIEST START STATIONS")
    trips.groupBy(
        "start_station_id", "start_station_name"
    ).count().orderBy(
        F.desc("count")
    ).show(10, truncate=False)

finally:
    spark.stop()
