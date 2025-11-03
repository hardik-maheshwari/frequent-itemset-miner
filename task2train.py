import json
import time
import re
import math
import os
import sys
from collections import Counter
from itertools import chain
from pyspark.sql import SparkSession

os.environ['PYSPARK_PYTHON'] = sys.executable
os.environ['PYSPARK_DRIVER_PYTHON'] = sys.executable
spark = SparkSession.builder \
    .config("spark.driver.memory", "2g") \
    .config("spark.executor.memory", "2g") \
    .getOrCreate()

sc = spark.sparkContext

start_time = time.time()
train_review_rdd = sc.emptyRDD()
business_text = sc.emptyRDD()
item_profiles = {}
user_profiles = {}

word_idf = {}
stop_words = set(word.strip() for word in open("tfidf-data/stopwords"))


def calculate_term_frequency(sentences):
    global word_idf
    word_count = {}
    if sentences is not None and sentences is not '':
        list_words = sentences.lower().strip().split(' ')
        for w in list_words:
            clean_word = re.sub("[(\\[,.!?:;\\])]", '', w).strip()
            if clean_word != '' and clean_word not in stop_words:
                if word_count.get(clean_word):
                    word_count[clean_word] += 1
                else:
                    word_count[clean_word] = 1
                    # idf-denominator
                    word_idf[clean_word] = word_idf.get(clean_word, 0) + 1
    max_frequency = max(word_count.values())
    term_frequencies = {key: value/max_frequency for key, value in word_count.items()}
    return term_frequencies


def read_data():
    global train_review_rdd
    train_review_rdd = sc.textFile("tfidf-data/train_review.json").map(json.loads)


def construct_idf_dict(total_number_of_documents):
    global word_idf
    for key, value in word_idf.items():
        word_idf[key] = math.log2(total_number_of_documents / value)


def construct_item_profiles():
    global train_review_rdd
    global business_text
    global item_profiles
    business_text = train_review_rdd.map(lambda x: (x['business_id'], x['text']))\
        .reduceByKey(lambda x, y: x + ' ' + y) \
        .map(lambda x: (x[0], calculate_term_frequency(x[1])))
    total_number_of_documents = business_text.count()
    construct_idf_dict(total_number_of_documents)
    item_profiles = business_text\
        .map(lambda x: (x[0], dict(Counter({key: value * word_idf[key] for key, value in x[1].items()})
                                   .most_common(200))))\
        .collectAsMap()


def get_user_profile_vector(set_of_business_ids):
    user_profile_vector = {}
    list_of_item_profile_dicts = [item_profiles[business_id] for business_id in set_of_business_ids]
    # list_of_keys = set.union(*(d.keys() for d in list_of_item_profile_dicts))
    list_of_keys = {key for key in chain(*list_of_item_profile_dicts)}

    total_businesses = len(set_of_business_ids)
    for key in list_of_keys:
        for business_item_profile in list_of_item_profile_dicts:

            if business_item_profile.get(key):
                user_profile_vector[key] = user_profile_vector.get(key, 0) + 1
    return {key: value/total_businesses for key, value in user_profile_vector.items()}


def construct_user_profiles():
    global train_review_rdd
    global user_profiles
    user_profiles = train_review_rdd.map(lambda x: (x['user_id'], x['business_id']))\
        .groupByKey()\
        .mapValues(set)\
        .map(lambda x: (x[0], get_user_profile_vector(x[1])))\
        .collectAsMap()


def write_model():
    global item_profiles
    global user_profiles
    model = {
        "item_profiles": item_profiles,
        "user_profiles": user_profiles
    }
    with open("model_task2.txt", mode="w") as op_file:
        json.dump(model, op_file)
    op_file.close()


read_data()
construct_item_profiles()
construct_user_profiles()
write_model()
print(time.time() - start_time)
