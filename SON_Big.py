import time
from pyspark.shell import sc
from itertools import combinations
from operator import add
import copy
import math

start_time = time.time()
frequent_itemsets_rdd = ""
rdd_size = 0
support = 4


def read_data():
    global frequent_itemsets_rdd
    global rdd_size

    frequent_itemsets_rdd = sc.textFile("user_state.csv") \
        .filter(lambda x: x != "user_id, state") \
        .map(lambda x: x.split(",")) \
        .groupByKey() \
        .map(lambda x: (set(x[1])))

    rdd_size = frequent_itemsets_rdd.count()


def get_largest_set_size(list_of_sets):
    return max(map(len, list_of_sets))


def get_subsets(super_set, set_size):
    return [set(i) for i in combinations(super_set, set_size)]


def count_occurrences(subset, partition_data, partition_support):
    count = 0
    for set_ in partition_data:
        if subset.issubset(set_):
            count += 1
        if count >= partition_support:
            return count
    return count


def get_qualifying_subsets(subsets, partition_data, partition_support):
    qualifying_subsets = []
    for subset in subsets:
        if count_occurrences(subset, partition_data, partition_support) >= partition_support:
            qualifying_subsets.append(subset)
    return qualifying_subsets


def get_union(sets_):
    if sets_ is not None and len(sets_) > 0:
        return set.union(*sets_)
    return set()


def get_candidates_with_apriori(partition):
    global support

    partition_data = copy.deepcopy(list(partition))
    partition_support_threshold = math.ceil(support * len(partition_data) / rdd_size)
    largest_set_size = get_largest_set_size(partition_data)
    candidates = []

    union_qualifying_sets = get_union(partition_data)
    for i in range(1, largest_set_size + 1):
        all_subsets = get_subsets(union_qualifying_sets, i)
        qualifying_subsets = get_qualifying_subsets(all_subsets, partition_data, partition_support_threshold)
        if len(qualifying_subsets) <= 0:
            break
        candidates.extend(qualifying_subsets)
        union_qualifying_sets = get_union(qualifying_subsets)
    return candidates


def get_counts_over_whole_dataset(partition, list_of_candidates):
    global support
    partition_data = copy.deepcopy(list(partition))
    qualifying_sets = []
    for candidate in list_of_candidates:
        qualifying_sets.append([tuple(candidate), count_occurrences(candidate, partition_data, support)])
    return qualifying_sets


def write_ouput(candidates, frequent_itemsets):
    formatted_result = "Candidates:\n"
    for i in candidates:
        for sets_ in i[1]:
            formatted_result += "(" + ", ".join("'" + ele + "'" for ele in sets_) + "),"
        formatted_result = formatted_result[:-1] + "\n\n"

    formatted_result += "Frequent Itemsets:\n"
    for i in frequent_itemsets:
        for sets_ in i[1]:
            formatted_result += "(" + ", ".join("'" + ele + "'" for ele in sets_) + "),"
        formatted_result = formatted_result[:-1] + "\n\n"

    with open("task2_output_hardik.txt", mode="w") as op_file:
        op_file.write(formatted_result)


def son_algorithm():
    global frequent_itemsets_rdd
    global support

    candidates = frequent_itemsets_rdd \
        .mapPartitions(get_candidates_with_apriori) \
        .map(lambda x: (len(x), sorted(tuple(x)))) \
        .groupByKey() \
        .map(lambda x: (x[0], map(tuple, x[1]))) \
        .map(lambda x: (x[0], sorted(list(set(x[1]))))) \
        .sortByKey()

    list_of_candidates = candidates \
        .map(lambda x: x[1]) \
        .flatMap(lambda x: x) \
        .map(lambda x: set(x)) \
        .collect()

    frequent_itemsets = frequent_itemsets_rdd \
        .mapPartitions(lambda x: get_counts_over_whole_dataset(x, list_of_candidates)) \
        .reduceByKey(add) \
        .filter(lambda x: x[1] >= support) \
        .map(lambda x: (len(x[0]), sorted(x[0]))) \
        .groupByKey() \
        .map(lambda x: (x[0], sorted(list(x[1])))) \
        .sortByKey()

    write_ouput(candidates.collect(), frequent_itemsets.collect())
    print("Duration: ", time.time() - start_time)


read_data()
son_algorithm()
