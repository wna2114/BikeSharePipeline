from pyspark.sql import SparkSession

# Start Spark
spark = (
    SparkSession.builder
    .appName("BikeSharePipeline")
    .master("local[*]")
    .getOrCreate()
)

# Create sample data
data = [
    ("Station A", 8, 32),
    ("Station B", 9, 45),
    ("Station C", 10, 28)
]

columns = ["station", "hour", "trips"]

df = spark.createDataFrame(data, columns)

# Display results
df.show()

# Stop Spark
spark.stop()