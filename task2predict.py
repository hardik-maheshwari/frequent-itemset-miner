import os
import sys
from pyspark.sql import SparkSession
import json

os.environ['PYSPARK_PYTHON'] = sys.executable
os.environ['PYSPARK_DRIVER_PYTHON'] = sys.executable
spark = SparkSession.builder \
    .config("spark.driver.memory", "2g") \
    .config("spark.executor.memory", "2g") \
    .getOrCreate()

sc = spark.sparkContext

model = {}
user_business_rdd = sc.emptyRDD()
valid_pairs = []


def get_model():
    global model
    with open("model_task2.txt") as js:
        model = json.load(js)


def get_cosine_similarity(user_profile_vector, item_profile_vector):
    denominator = (sum(map(lambda x: x * x, user_profile_vector.values()))) ** 0.5 \
                  * (sum(map(lambda x: x * x, item_profile_vector.values()))) ** 0.5
    numerator = 0
    for key in item_profile_vector.keys():
        numerator += user_profile_vector.get(key, 0)
    return numerator/denominator if denominator > 0 else 0


def read_data():
    global user_business_rdd
    user_business_rdd = sc.textFile("tfidf-data/test_review.json").map(json.loads)


def get_valid_pairs():
    global user_business_rdd
    global valid_pairs
    valid_pairs = user_business_rdd\
        .map(lambda x: (x["user_id"], x["business_id"]
                                          , get_cosine_similarity(model["user_profiles"].get(x["user_id"], {})
                                                                  , model["item_profiles"].get(x["business_id"], {}))))\
        .filter(lambda x: x[2] >= 0.01)\
        .collect()


def write_output():
    global valid_pairs
    with open("task2.predict", mode="w") as op_file:
        for pair in valid_pairs:
            js = {
                "user_id": pair[0],
                "business_id": pair[1],
                "sim": pair[2]
            }
            op_file.write(json.dumps(js))
            op_file.write("\n")
    op_file.close()


get_model()
read_data()
get_valid_pairs()
write_output()
