#!/usr/bin/env python
# coding: utf-8

# In[3]:
import json
import re

# In[4]:
from pyspark import SparkContext

# In[5]:
sc = SparkContext("local[2]", "assignment2_part1")

# In[6]:
input_path = 'file:///home/e12332267/2026/EX2/reviews_devset.json'
stopword_path = "stopwords.txt"

# In[7]:
#Open stopwords
with open(stopword_path, "r") as f:
    stopwords = set(w.strip().lower() for w in f if w.strip()) #creating a set to make lookups faster

# In[8]:
broadcast_stop = sc.broadcast(stopwords) #this makes them available to all workers

# In[9]:
result = re.compile(r'[ \s\t\d\(\)\[\]\{\}\.\!\?\,\;\+\=\-\_\"\'\~\#\@\&\*\%\€\$\ß\\\/ ]')

# In[10]:
## define tokenization
def tokenize(text):
    if text is None:
        return []
    stopwords = broadcast_stop.value
    tokens = result.split(text.lower())
    return [ token for token in tokens if len(token) > 1 and token not in stopwords]


# In[11]:
raw_dataset = sc.textFile(input_path)

# In[12]:
#parse dataset
parsed_dataset = raw_dataset.map(lambda line: json.loads(line))

# In[13]:
reviews = parsed_dataset.map(lambda r: (r["category"], r.get("reviewText", "")))

# In[14]:
##Preprocess reviews
preprocessed_reviews = (
    reviews
    .map(lambda x: (x[0], set(tokenize(x[1]))))
    .filter(lambda x: len(x[1]) > 0)
    .cache()
)


# In[15]:
### Validation Cell
#raw_dataset.take(1)
#parsed_dataset.take(1)
#preprocessed_reviews.take(5)
#sample = preprocessed_reviews.take(1)
#print(sample)
#print(type(sample[0][0]))


# In[16]:
N = preprocessed_reviews.count()
#print(N)

# In[17]:
#For comparison
#raw = raw_dataset.count()
#print(raw)
#print(raw-N)

# In[18]:
category_map_to_one = preprocessed_reviews.map(lambda x: (x[0], 1)) ##This limits to one count contribution per document

# In[19]:
## Inspect category
#category_map_to_one.take(995)

# In[20]:
category_count = category_map_to_one.reduceByKey(lambda a, b: a+b)
#category_count.take(5)

# In[21]:
category_result_sorted = category_count.sortByKey()
category_result_sorted.collect()

# In[23]:
###Check to see if we lost anything
#sum_of_category_counts = category_count.map(lambda x: x[1]).sum()
#print(sum_of_category_counts) 

# In[22]:
#Check if still unchanged
#preprocessed_reviews.take(3)

# In[24]:
term_ones = preprocessed_reviews.flatMap(
    lambda x: [(term, 1) for term in x[1]]
)

# In[25]:
#term_ones.take(1)

# In[26]:
term_doc_counts = term_ones.reduceByKey(lambda a, b: a+b )
#term_doc_counts.take(5)

# In[27]:
#validation
max_term = term_doc_counts.map(lambda x: x[1]).max()  #this cannot be more than the total amount of docs
#print(max_term)

term_doc_counts.takeOrdered(20, key=lambda x: -x[1])

# In[28]:
###Next step: Number of document in which each term occurs globally
term_category_ones = preprocessed_reviews.flatMap(
    lambda x: [((term, x[0]), 1) for term in x[1]]
)

#term_category_ones.take(20)

# In[29]:
##Sum document contrbutions per term
term_category_counting = term_category_ones.reduceByKey(lambda a, b: a+b)
#term_category_counting.take(20)

# In[30]:
##SUm them up
term_category_counted_best = term_category_counting.takeOrdered(
    20,
    key = lambda x: -x[1]
)

#confirm output 
##for (term,category), count in term_category_counted_best:
##    print(term, category, count)

# In[31]:
##Next cell: chi-square: defining function and computing
term_category_by_term = term_category_counting.map(
    lambda x: (x[0][0], (x[0][1], x[1]))
)

term_total = term_category_by_term.join(term_doc_counts)

term_category_with_term_total = term_total.map(
    lambda x: (
        x[1][0][0],
        (x[0], x[1]
         [0][1], x[1][1]) 
    )
)


# In[32]:
#attach all 
chi_square_input = term_category_with_term_total.join(category_count)

# In[33]:
#Compute chi-square
def compute_chi_square(row):
    category = row[0]
    term, A, term_total = row[1][0]
    category_total=row[1][1]

    B = term_total - A
    C = category_total-A
    D = N - A - B - C

    denominator = (A+B)*(C+D)*(A+C)*(B+D)

    if denominator == 0:
        chi_square=0.0
    else:
        chi_square=(N*((A*D-B*C)**2)) / denominator

    return (category, (term, chi_square))


# In[34]:
chi_square_values = chi_square_input.map(compute_chi_square)

# In[35]:
##Set top 75
top=75

def organizelist(term_list):
    return sorted(
        term_list,
        key=lambda x: (-x[1], x[0])
    )[:top]


# In[36]:
##Compute top 75
top_terms_per_category = chi_square_values.combineByKey(
    lambda value: [value],
    lambda acc, value: organizelist(acc + [value]),
    lambda acc1, acc2: organizelist(acc1+acc2)
)

# In[77]:
#vlidate
#chi_square_values.take(5)

# In[37]:
###Check number of categories for vlaidation
#cc = category_count.count()
#ct = top_terms_per_category.count()
#print(cc)
#print(ct)

# In[38]:
chi_square_values.keys().distinct().collect()

# In[39]:
#term_category_counting.take(5)

# In[40]:
##Troubleshooting done, continue
#sorting
sorted_list = top_terms_per_category.sortByKey()

# In[101]:
#sorted_list.take(2)

# In[41]:
##Fortmat the output
def format_category_line(row):
    category = row[0]
    termscore = row[1]

    formatted=[
    f"{term}:{score}"
    for term, score in termscore
    ]
    return category + " " + " ".join(formatted)

# In[42]:
## call above function
category_lines=sorted_list.map(format_category_line)

# In[43]:
selected = sorted_list.flatMap(
    lambda x: [term for term, score in x[1]]
)

# In[44]:
##Build final dictionary
Dterms = selected.distinct().sortBy(lambda term: term)
Diline = " ".join(Dterms.collect())

# In[45]:
#print(type(Diline))
#print(len(Diline))
#print(Diline[:50])

# In[46]:
##Collect all lines
Clines = category_lines.collect()
outputlines=Clines+[Diline]

# In[47]:
with open("test_rdd.txt", "w") as f:
    for line in outputlines:
        f.write(line+"\n")

