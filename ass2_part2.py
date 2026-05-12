# -*- coding: utf-8 -*-


import time
import re
import json
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    RegexTokenizer,
    StopWordsRemover,
    CountVectorizer,
    IDF,
    ChiSqSelector,
    StringIndexer
)



# try to log but not work
import logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

#start session
spark = SparkSession.builder \
    .appName("ass2_part2") \
    .getOrCreate()


#Global variables
amazon_path = "hdfs:///dic_shared/amazon-reviews/full/reviews_devset.json"
output_path = "hdfs:///user/e11946552/output_ds"
stopword_path = "/home/e11946552/stopwords.txt"
TOKENIZATION_PATTERN = r"[ \t\d\(\)\[\]\{\}\.\!\?,;:+=\-_\"'~#@&\*%€\$§\\/]+"
num_features = 2000

#function to load stopword
def load_stopwords_list(spark, filepath):
    """
    this is a function that in case the stopword is empty will try again
    and if it fail it will use the default of spark english
    but will reduce the accurancy by a lot
    Loads stopwords from file or falls back to default English stopwords.
    
    Args:
        spark: Active SparkSession
        filepath: Path to text file with stopwords (one per line)
        
    Returns:
        List of stopwords
    """
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        stopwords_list = [line.strip().lower() for line in lines if line.strip()]
        if not stopwords_list:
            raise ValueError("Stopwords file loaded successfully but was empty.")
        return stopwords_list
    except FileNotFoundError:
        logging.warning(f"Stopwords file '{filepath}' not found. Using default English stopwords.")
        return StopWordsRemover.loadDefaultStopWords("english")
    except Exception as e:
        logging.error(f"Error loading stopwords from {filepath}: {e}")
        logging.warning("Using default English stopwords instead.")
        return StopWordsRemover.loadDefaultStopWords("english")


start_time = time.time()
# ---------------------------------------
# Load data
# ---------------------------------------

# initialize df , each step will than add a new part to it, memory efficent
df = spark.read.json(amazon_path).select("category", "reviewText").dropna()
"""
# 3. Repartition + cache BEFORE the pipeline
df = df.repartition(200)
df = df.cache()
df.count() 
"""
# ---------------------------------------
# Pipeline stages
# ---------------------------------------

#convert categoriess into unique numbers -> lable for ML
#skip unseen category douring testing
label_indexer = StringIndexer(inputCol="category", outputCol="label", handleInvalid="skip")

#tokenization
regex_tokenizer = RegexTokenizer(
    inputCol = "reviewText",
    outputCol = "tokens",
    pattern = TOKENIZATION_PATTERN,
    gaps = True, #pattern are gaps
    toLowercase= True #default
)


#load stopword into a list only one time
try:
    stopwords_df = spark.read.text("hdfs:///user/e11946552/stopwords.txt")
    stopword_list = [row.value.strip().lower() for row in stopwords_df.collect()]
except Exception as e:
    print("Could not load custom stopwords from HDFS, using Spark default.")
    stopword_list = []

# Fallback if file is empty or unreadable
if not stopword_list:
    stopword_list = StopWordsRemover.loadDefaultStopWords("english")
#stopword remover
stopwords_remover = StopWordsRemover(
    inputCol = "tokens",
    outputCol = "filtered_tokens",
    stopWords = stopword_list
)



#CountVectorizer(TF)
#output SparseVector:(Size, [Indices], [Values]) for each row
count_vectorizer = CountVectorizer(
    inputCol = "filtered_tokens",
    outputCol = "raw_features",
    vocabSize=5000,
    minDF=5
)


# IDF Inverse Document Frequency
# idf = log((N + 1) / (df + 1))
idf = IDF(
    inputCol = "raw_features",
    outputCol = "features"
)


# ChiSqSelector : select feature using lable
chi2_selector = ChiSqSelector(
    numTopFeatures = num_features,
    featuresCol = "features",
    outputCol = "selected_features",
    labelCol = "label"
)



pipeline = Pipeline(
    stages = [
        label_indexer,
        regex_tokenizer,
        stopwords_remover,
        count_vectorizer,
        idf,
        chi2_selector
    ]
)

# ---------------------------------------
# Extract selected tokens
# ---------------------------------------

# use DAG to design the workflow better
logging.info("Fitting the pipeline: start")
model = pipeline.fit(df)
logging.info("Fitting the pipeline: done")

# CountVectorizerModel: only stage to access selected vocabulary
cv_model = model.stages[3]
vocabulary = cv_model.vocabulary

# selected indices of key features for prediction, global for all rows
chi2_model = model.stages[5]
selected_indices = sorted(chi2_model.selectedFeatures)
selected_token = [vocabulary[i] for i in selected_indices]

end_time = time.time()
elapsed = end_time - start_time
print(f"Total execution time: {elapsed:.2f} seconds")

# ---------------------------------------
# Save output
# ---------------------------------------
"""
with open("output_ds.txt", "w") as f:
    f.write(" ".join(selected_token))
"""
# saving using spark create a foudler and write to it
spark.createDataFrame([( " ".join(selected_token), )], ["token"]) \
     .coalesce(1) \
     .write \
     .mode("overwrite") \
     .text(output_path)


