#in between step number 2: added the doc counts and categorization

#!/usr/bin/env python
# coding: utf-8

# In[19]:
import json
import re

# In[20]:
from pyspark import SparkContext


# In[21]:
sc = SparkContext("local[2]", "assignment2_part1")

# In[66]:
input_path = 'file:///home/e12332267/2026/EX2/reviews_devset.json'
stopword_path = "stopwords.txt"

# In[67]:
#Open stopwords
with open(stopword_path, "r") as f:
    stopwords = set(w.strip().lower() for w in f if w.strip()) #creating a set to make lookups faster

# In[68]:
broadcast_stop = sc.broadcast(stopwords) #this makes them available to all workers

# In[69]:
result = re.compile(r'[ \s\t\d\(\)\[\]\{\}\.\!\?\,\;\+\=\-\_\"\'\~\#\@\&\*\%\€\$\ß\\\/ ]')


# In[78]:
## define tokenization
def tokenize(text):
    if text is None:
        return []
    stopwords = broadcast_stop.value
    tokens = result.split(text.lower())
    return [ token for token in tokens if len(token) > 1 and token not in stopwords]


# In[79]:
raw_dataset = sc.textFile(input_path)


# In[80]:
#parse dataset
parsed_dataset = raw_dataset.map(lambda line: json.loads(line))

# In[81]:
reviews = parsed_dataset.map(lambda r: (r["category"], r.get("reviewText", "")))

# In[82]:
##Preprocess reviews
preprocessed_reviews = (
    reviews
    .map(lambda x: (x[0], set(tokenize(x[1]))))
    .filter(lambda x: len(x[1]) > 0)
    .cache()
)


# In[ ]:
#Checking output
raw_dataset.take(1)
parsed_dataset.take(1)
preprocessed_reviews.take(5)

# In[87]:
#checking the form of the output
sample = preprocessed_reviews.take(1)


# In[ ]:
print(sample)
print(type(sample[0][0]))


# In[91]:
N = preprocessed_reviews.count()


# In[92]:
print(N)

# In[98]:
#For comparison
raw = raw_dataset.count()
print(raw)
print(raw-N)


# In[104]:
category_map_to_one = preprocessed_reviews.map(lambda x: (x[0], 1)) ##This limits to one count contribution per document


# In[ ]:
## Inspect category
category_map_to_one.take(995)


# In[113]:
category_count = category_map_to_one.reduceByKey(lambda a, b: a+b)
category_count.take(5)


# In[115]:
category_result_sorted = category_count.sortByKey()
category_result_sorted.collect()


# In[119]:
###Check to see if we lost anything
sum_of_category_counts = category_count.map(lambda x: x[1]).sum()
print(sum_of_category_counts) ##should be 22


# In[18]:
#Note: this does NOT stop the kernel
sc.stop