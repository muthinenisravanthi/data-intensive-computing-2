import json
import re
from pyspark.sql import SparkSession
import os
import argparse
from pathlib import Path



parser = argparse.ArgumentParser()
parser.add_argument("-d", "--dataset", help="Location of the dataset", required=True)
parser.add_argument("-sw", "--stopwords", help="Location of the stopwords file", required=True)
parser.add_argument("-o", "--output", help="Output directory", required=True)
args = parser.parse_args()

TOP_K = 75

##Start the spark session. Set local[2] to limit resource use, for all available ones * can be used 
spark = SparkSession.builder \
    .appName("part_1") \
    .master("local[2]") \
    .getOrCreate()

sc = spark.sparkContext

#open stopwords file, use the argument from script input 
with open(args.stopwords, "r") as f:
    stopwords = set(w.strip().lower() for w in f if w.strip())
    
#broadcast so every spark worker has access, instead of all of them having to read it themselves. This is not efficient
broadcast_stop = sc.broadcast(stopwords)

#Same as in assignment 1
regex = re.compile(r'[ \s\t\d\(\)\[\]\{\}\.\!\?\,\;\+\=\-\_\"\'\~\#\@\&\*\%\€\$\ß\\\/ ]')

# Tokenize by using the regex from above, the stopwords, and filtering out everything of length 1
def tokenize(text):
    if text is None:
        return []
    stopwords = broadcast_stop.value
    tokens = regex.split(text.lower())
    return [token for token in tokens if len(token) > 1 and token not in stopwords]

#load dataset, to which is pointed in the script input argument
raw_dataset = sc.textFile(args.dataset)
parsed_dataset = raw_dataset.map(lambda line: json.loads(line))

reviews = parsed_dataset.map(lambda r: (r["category"], r.get("reviewText", "")))

#Note: filters out empty reviews, if any (or stopword only reviews that got empty). 
preprocessed_reviews = (
    reviews
    .map(lambda x: (x[0], set(tokenize(x[1]))))
    .filter(lambda x: len(x[1]) > 0)
    .cache()
)

#This is the amount of reviews that remains and is useful. Without this line, the above code didn't run
N = preprocessed_reviews.count()

#Per category
category_count = (
    preprocessed_reviews
    .map(lambda x: (x[0], 1))
    .reduceByKey(lambda a, b: a + b)
)

#Total docs containing a term
term_doc_counts = (
    preprocessed_reviews
    .flatMap(lambda x: [(term, 1) for term in x[1]])
    .reduceByKey(lambda a, b: a + b)
)

#Total docs containing term in category
term_category_counting = (
    preprocessed_reviews
    .flatMap(lambda x: [((term, x[0]), 1) for term in x[1]])
    .reduceByKey(lambda a, b: a + b)
)

term_category_by_term = term_category_counting.map(
    lambda x: (x[0][0], (x[0][1], x[1]))
)

term_total = term_category_by_term.join(term_doc_counts)

term_category_with_term_total = term_total.map(
    lambda x: (
        x[1][0][0],
        (x[0], x[1][0][1], x[1][1])
    )
)

chi_square_input = term_category_with_term_total.join(category_count)

# Chi-square
def compute_chi_square(row):
    category = row[0]
    term, A, term_total = row[1][0]
    category_total = row[1][1]
    if term_total < 50:
        return (category, (term, 0.0)) 
    B = term_total - A
    C = category_total - A
    D = N - A - B - C

    denominator = (A+B)*(C+D)*(A+C)*(B+D)

    if denominator == 0:
        chi_square = 0.0
    else:
        chi_square = (N*((A*D - B*C)**2)) / denominator

    return (category, (term, chi_square))

chi_square_values = chi_square_input.map(compute_chi_square)

def organizelist(term_list):
    return sorted(term_list, key=lambda x: (-x[1], x[0]))[:TOP_K]

top_terms_per_category = chi_square_values.combineByKey(
    lambda value: [value],
    lambda acc, value: organizelist(acc + [value]),
    lambda acc1, acc2: organizelist(acc1 + acc2)
)

sorted_list = top_terms_per_category.sortByKey()

def format_category_line(row):
    category = row[0]
    termscore = row[1]
    formatted = [f"{term}:{score}" for term, score in termscore]
    return category + " " + " ".join(formatted)

category_lines = sorted_list.map(format_category_line)

selected = sorted_list.flatMap(lambda x: [term for term, score in x[1]])
Dterms = selected.distinct().sortBy(lambda term: term)

Diline = " ".join(Dterms.collect())

Clines = category_lines.collect()
outputlines = Clines + [Diline]

##Write the output file
os.makedirs(args.output, exist_ok=True)
with open(Path(args.output, "rdd.txt"), "w") as f:
    for line in outputlines:
        f.write(line + "\n")

#stop spark
spark.stop()
