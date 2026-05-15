import argparse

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

parser = argparse.ArgumentParser()
parser.add_argument("-d", "--dataset", help="Location of the dataset", required=True)
parser.add_argument("-sw", "--stopwords", help="Location of the stopwords file", required=True)
parser.add_argument("-o", "--output", help="Output directory", required=True)
args = parser.parse_args()

# if use_local:
#     DATASET_PATH = "./data/reviews_devset.json"
#     STOPWORDS_PATH = "./data/stopwords.txt"
# else:
#     STOPWORDS_PATH = "./stopwords.txt"
#     if use_full:
#         DATASET_PATH = "hdfs:///dic_shared/amazon-reviews/full/reviewscombined.json"
#     else:
#         DATASET_PATH = "hdfs:///dic_shared/amazon-reviews/full/reviews_devset.json"

# Initialize Spark Session
spark = SparkSession.builder \
    .appName("Part2") \
    .master("local[*]") \
    .getOrCreate()

#output_path = "hdfs:///user/e175705574/output_ds"
#output_path = "hdfs:///user/e12550974/output_ds"

# ---------------------------------------
# Load data
# ---------------------------------------

df = spark.read.json(args.dataset).select("category", "reviewText").dropna()

# ---------------------------------------
# Pipeline stages
# ---------------------------------------

TOKENIZATION_PATTERN = r"[ \t\d\(\)\[\]\{\}\.\!\?,;:+=\-_\"'~#@&\*%€\$§\\/]+"

tokenizer = RegexTokenizer(
    inputCol = "reviewText",
    outputCol = "tokens",
    pattern = TOKENIZATION_PATTERN
)

# Load stopwords
try:
    stopwords_df = spark.read.text(args.stopwords)
    stopword_list = [row.value.strip().lower() for row in stopwords_df.collect()]
except Exception as e:
    print("Could not load custom stopwords from HDFS, using Spark default.")
    stopword_list = StopWordsRemover.loadDefaultStopWords("english")

stopwords_remover = StopWordsRemover(
    inputCol = "tokens",
    outputCol = "filtered_tokens",
    stopWords = stopword_list
)

# Convert categories into unique numbers -> label for ML
label_indexer = StringIndexer(
    inputCol="category",
    outputCol="label",
    handleInvalid="skip" # Skip invalid categories douring testing
)

# CountVectorizer(TF)
# Outputs SparseVector:(Size, [Indices], [Values]) for each row
count_vectorizer = CountVectorizer(
    inputCol = "filtered_tokens",
    outputCol = "raw_features",
    minDF = 5 # Minimum number required for a term to appear in different documents
)

# IDF Inverse Document Frequency
# idf = log((N + 1) / (df + 1))
idf = IDF(
    inputCol = "raw_features",
    outputCol = "features"
)

# ChiSqSelector : select feature using lable
chisqr_selector = ChiSqSelector(
    numTopFeatures = 2000,
    featuresCol = "features",
    outputCol = "selected_features",
    labelCol = "label"
)

pipeline = Pipeline(
    stages = [
        tokenizer,
        stopwords_remover,
        label_indexer,
        count_vectorizer,
        idf,
        chisqr_selector
    ]
)

# ---------------------------------------
# Extract selected tokens
# ---------------------------------------

model = pipeline.fit(df)

# CountVectorizerModel: only stage to access selected vocabulary
cv_model = model.stages[3]
vocabulary = cv_model.vocabulary

# selected indices of key features for prediction, global for all rows
chi2_model = model.stages[5]
selected_indices = sorted(chi2_model.selectedFeatures)
selected_token = [vocabulary[i] for i in selected_indices]

# ---------------------------------------
# Save output
# ---------------------------------------

# saving using spark create a folder and write to it
spark.createDataFrame([( " ".join(selected_token), )], ["token"]) \
     .coalesce(1) \
     .write \
     .mode("overwrite") \
     .text(args.output)

# result = model.transform(df)
# result.select("category", "features").show()