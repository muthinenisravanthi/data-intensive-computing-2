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


from pyspark.ml.feature import StandardScaler, Normalizer
from pyspark.ml.classification import LinearSVC, OneVsRest
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

from pyspark.ml.tuning import ParamGridBuilder, CrossValidator
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark import StorageLevel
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
spark.sparkContext.setLogLevel("ERROR")



print("\n" + "-" * 120 + "\n")

#Global variables
amazon_path = "hdfs:///dic_shared/amazon-reviews/full/reviews_devset.json"
output_path = "hdfs:///user/e11946552/output_ds"
stopword_path = "/home/e11946552/stopwords.txt"
TOKENIZATION_PATTERN = r"[ \t\d\(\)\[\]\{\}\.\!\?,;:+=\-_\"'~#@&\*%€\$§\\/]+"
num_features = 2000

start_time = time.time()
# ---------------------------------------
# Load data
# ---------------------------------------

# initialize df , each step will than add a new part to it, memory efficent
df = spark.read.json(amazon_path).select("category", "reviewText").dropna()


stopwords_df = spark.read.text("hdfs:///user/e11946552/stopwords.txt")
stopword_list = [row.value.strip().lower() for row in stopwords_df.collect()]


def get_pipeline(num_features, stopword_list):
    label_indexer = StringIndexer(inputCol="category", outputCol="label", handleInvalid="skip")
    regex_tokenizer = RegexTokenizer( inputCol = "reviewText",outputCol = "tokens",pattern = TOKENIZATION_PATTERN, gaps = True, toLowercase= True )
    stopwords_remover = StopWordsRemover( inputCol = "tokens", outputCol = "filtered_tokens", stopWords = stopword_list)
    count_vectorizer = CountVectorizer( inputCol = "filtered_tokens", outputCol = "raw_features", vocabSize=5000, minDF=5)
    idf = IDF(inputCol = "raw_features", outputCol = "features")

    # stages we need for parameter testing
    # STAGE 5
    chi2_selector = ChiSqSelector(numTopFeatures = num_features,featuresCol = "features",outputCol = "selected_features",labelCol = "label")
    normalizer = Normalizer(inputCol="selected_features",outputCol="norm_features",p=2.0)

    return  Pipeline(
        stages = [
            label_indexer,
            regex_tokenizer,
            stopwords_remover,
            count_vectorizer,
            idf,
            chi2_selector,
            normalizer
        ]
    )
    
def get_post_pipeline():

    svc = LinearSVC(
        featuresCol="norm_features",
        labelCol="label",
        standardization=True
    )
    ovr = OneVsRest(
        classifier=svc,
        labelCol="label",
        featuresCol="norm_features"
    )
    return Pipeline(stages=[ovr])


train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)

pre_pipeline = get_pipeline(2000, stopword_list)
pre_model = pre_pipeline.fit(train_df)
train_after_pre = pre_model.transform(train_df)
test_after_pre = pre_model.transform(test_df)
train_after_pre = train_after_pre.persist(StorageLevel.MEMORY_AND_DISK)
logging.info(f"persist {train_after_pre.count()} records for training")
print("\n" + "-" * 120 + "\n")

post_pipeline = get_post_pipeline()

stages = post_pipeline.getStages()
ovr_stage = stages[0]
svc_internal = ovr_stage.getClassifier()


paramGrid = ParamGridBuilder() \
    .addGrid(svc_internal.standardization, [True,False]) \
    .addGrid(svc_internal.regParam, [0.01,0.1,1]) \
    .addGrid(svc_internal.maxIter, [10,50]) \
    .build()
# the evaluation metrics used in the cross validation to decide which parameter are better



evaluator = MulticlassClassificationEvaluator(metricName="f1")


# Cross validation split in to test and validation, seems like there is no optimization and each test will start from zero
# but im not sure about it. Parallelism will use 6 if possible. 
cv = CrossValidator(
    estimator=post_pipeline,
    estimatorParamMaps=paramGrid,
    evaluator=evaluator,
    seed=42,
    numFolds=3
)
# fit the model finally NB: until this point everithing was Lazy 
cv_model = cv.fit(train_after_pre)
print("\n" + "-" * 120 + "\n")


# ==============================================================================
# 1. Print Cross-Validation Hyperparameter Tuning Results
# ==============================================================================
results = cv_model.avgMetrics
params = cv_model.getEstimatorParamMaps()

for score, param_map in zip(results, params):
    print(f"Score: {score:.4f}")
    for p, v in param_map.items():
        print(f"  - {p.name}: {v}")
    print("-" * 20)


# ==============================================================================
# 2. Evaluate Best Model on the Test Set to Get the Final F1 Value
# ==============================================================================
# Generate predictions on the test set using the best found model
test_f1_value = evaluator.evaluate(cv_model.transform(test_after_pre))

print("\n" + "=" * 120)
print(f" FINAL TEST SET F1-SCORE: {test_f1_value}")
print("=" * 120 + "\n")

train_after_pre.unpersist()


# ==============================================================================
# Pipeline for chi2 500 features
# ==============================================================================


pre_pipeline = get_pipeline(500, stopword_list)
pre_model = pre_pipeline.fit(train_df)
train_after_pre = pre_model.transform(train_df)
test_after_pre = pre_model.transform(test_df)
train_after_pre = train_after_pre.persist(StorageLevel.MEMORY_AND_DISK)
logging.info(f"persist {train_after_pre.count()} records for training")
print("\n" + "-" * 120 + "\n")

post_pipeline = get_post_pipeline()

stages = post_pipeline.getStages()
ovr_stage = stages[0]
svc_internal = ovr_stage.getClassifier()


# this test is with standarizer stage on off (using withStd) , and standarization off in the classifier
paramGrid = ParamGridBuilder() \
    .addGrid(svc_internal.standardization, [True,False]) \
    .addGrid(svc_internal.regParam, [0.01,0.1,1]) \
    .addGrid(svc_internal.maxIter, [10,50]) \
    .build()
# the evaluation metrics used in the cross validation to decide which parameter are better



evaluator = MulticlassClassificationEvaluator(metricName="f1")


# Cross validation split in to test and validation, seems like there is no optimization and each test will start from zero
# but im not sure about it. Parallelism will use 6 if possible. 
cv = CrossValidator(
    estimator=post_pipeline,
    estimatorParamMaps=paramGrid,
    evaluator=evaluator,
    seed=42,
    numFolds=3
)
# fit the model finally NB: until this point everithing was Lazy 
cv_model = cv.fit(train_after_pre)
print("\n" + "-" * 120 + "\n")


# ==============================================================================
# 1. Print Cross-Validation Hyperparameter Tuning Results
# ==============================================================================
results = cv_model.avgMetrics
params = cv_model.getEstimatorParamMaps()

for score, param_map in zip(results, params):
    print(f"Score: {score:.4f}")
    for p, v in param_map.items():
        print(f"  - {p.name}: {v}")
    print("-" * 20)


# ==============================================================================
# 2. Evaluate Best Model on the Test Set to Get the Final F1 Value
# ==============================================================================
# Generate predictions on the test set using the best found model
test_f1_value = evaluator.evaluate(cv_model.transform(test_after_pre))

print("\n" + "=" * 120)
print(f" FINAL TEST SET F1-SCORE: {test_f1_value}")
print("=" * 120 + "\n")