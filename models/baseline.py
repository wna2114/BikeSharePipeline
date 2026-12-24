
import os

os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["PATH"] = r"C:\hadoop\bin" + os.pathsep + os.environ["PATH"]
os.environ["JAVA_HOME"] = r"C:\Program Files\Eclipse Adoptium\jdk-21.0.13.10002-hotspot"

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (
    SparkSession.builder
    .appName("SeasonalNaiveBaseline")
    .master("local[*]")
    .getOrCreate()
)

# Load the 2024 validation dataset
data = spark.read.parquet(
    "C:/Users/wania/Desktop/BikeSharePipeline/src/features/data/processed/validation"
)

# Use last week's demand as our prediction
predictions = (
    data
    .filter(F.col("lag_168").isNotNull())
    .withColumn("prediction", F.col("lag_168"))
)

# Calculate evaluation metrics
results = predictions.select(
    F.avg(
        F.abs(F.col("trip_count") - F.col("prediction"))
    ).alias("MAE"),

    F.sqrt(
        F.avg(
            F.pow(F.col("trip_count") - F.col("prediction"), 2)
        )
    ).alias("RMSE"),

    F.avg(
        F.when(
            (F.col("trip_count") + F.col("prediction")) == 0,
            0.0
        ).otherwise(
            200.0 * F.abs(F.col("trip_count") - F.col("prediction")) /
            (F.col("trip_count") + F.col("prediction"))
        )
    ).alias("sMAPE")
)

print("SEASONAL NAIVE BASELINE RESULTS")
results.show()

print("Number of predictions:", predictions.count())

spark.stop()
