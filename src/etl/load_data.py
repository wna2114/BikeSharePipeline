import os

os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["PATH"] = r"C:\hadoop\bin" + os.pathsep + os.environ["PATH"]
os.environ["JAVA_HOME"] = r"C:\Program Files\Eclipse Adoptium\jdk-21.0.13.10002-hotspot"
from pathlib import Path
from pyspark.sql import functions as F
import re

from pyspark.sql import SparkSession


# Find the project directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA = PROJECT_ROOT / "data" / "raw"

# starts spark so python can process our data
def create_spark_session():
    """Create our local Spark application."""
    return (
        SparkSession.builder
        .appName("BikeSharePipeline")
        .master("local[*]")
        .getOrCreate()
    )

# standardizes column names across CSV's
def standardize_columns(df):
    """Rename inconsistent CSV headers into a common format."""

    column_mapping = {
        "tripid": "trip_id",
        "tripduration": "trip_duration",
        "startstationid": "start_station_id",
        "starttime": "start_time",
        "startstationname": "start_station_name",
        "endstationid": "end_station_id",
        "endtime": "end_time",
        "endstationname": "end_station_name",
        "bikeid": "bike_id",
        "usertype": "user_type",
        "bikemodel": "bike_model"
    }

    for old_name in df.columns:
        # Remove spaces, underscores and punctuation
        normalized = re.sub(
            r"[^a-z0-9]", "", old_name.lower()
        )

        new_name = column_mapping.get(normalized)

        if new_name:
            df = df.withColumnRenamed(old_name, new_name)

    return df


def clean(df):
    # Parse timestamps into Spark timestamp values
    for c in ["start_time", "end_time"]:
        df = df.withColumn(
            c,
            F.coalesce(
                F.try_to_timestamp(F.col(c), F.lit("yyyy-MM-dd HH:mm:ss")),
                F.try_to_timestamp(F.col(c), F.lit("M/d/yyyy H:mm")),
            )
        )

    # Convert numeric columns
    for c in [
        "trip_id", "trip_duration", "start_station_id",
        "end_station_id", "bike_id"
    ]:
        df = df.withColumn(
            c, F.col(c).try_cast("double").try_cast("int")
        )

    # Clean station names
    for c in ["start_station_name", "end_station_name"]:
        df = df.withColumn(c, F.trim(F.col(c)))

    # Standardize membership labels
    df = df.withColumn(
        "user_type",
        F.trim(F.regexp_replace(F.col("user_type"), " Member$", ""))
    )

    df = df.replace("Annual", "Member", subset=["user_type"])

    return df


def combine(dfs):
    result = dfs[0]
    for other in dfs[1:]:
        result = result.unionByName(other, allowMissingColumns=True)
    return result

def read_year(spark, year_folder):
    return combine([
        standardize_columns(spark.read.option("header", "true").csv(str(f)))
        for f in sorted(year_folder.rglob("*.csv"))
    ])

def main():
    spark = create_spark_session()

    try:
        trips = combine([
            clean(read_year(spark, RAW_DATA / year))
            for year in ["2023", "2024", "2025"]
        ])

        output = PROJECT_ROOT / "data" / "processed" / "trips"
        trips.write.mode("overwrite").parquet(str(output))

        saved = spark.read.parquet(str(output))
        print("Total rows:", saved.count())
        saved.groupBy("user_type").count().show()
        saved.select([
            F.sum(F.col(c).isNull().cast("int")).alias(c)
            for c in saved.columns
        ]).show()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
