
import os

os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["PATH"] = r"C:\hadoop\bin" + os.pathsep + os.environ["PATH"]
os.environ["JAVA_HOME"] = r"C:\Program Files\Eclipse Adoptium\jdk-21.0.13.10002-hotspot"

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (
    SparkSession.builder
    .appName("BikeShareDataSplit")
    .master("local[*]")
    .getOrCreate()
)

# Load engineered features
data = spark.read.parquet(
    "C:/Users/wania/Desktop/BikeSharePipeline/data/processed/engineered_features"
)

# Chronological split
train = data.filter(
    F.year("hour") == 2023
)

validation = data.filter(
    F.year("hour") == 2024
)

test = data.filter(
    F.year("hour") == 2025
)

# Save each dataset
train.write.mode("overwrite").parquet(
    "data/processed/train"
)

validation.write.mode("overwrite").parquet(
    "data/processed/validation"
)

test.write.mode("overwrite").parquet(
    "data/processed/test"
)

# Print dataset sizes
print("Training records:", train.count())
print("Validation records:", validation.count())
print("Testing records:", test.count())

spark.stop()
