#!/usr/bin/env python
# coding: utf-8

# In[19]:


import json
import re


# In[20]:


from pyspark import SparkContext


# In[21]:


#spark = (SparkSession.builder.appname("DIC_Assignment2").getOrCreate())
sc = SparkContext("local[2]", "assignment2_part1")


# In[35]:


import os
print(os.getcwd())
print(os.listdir("."))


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


# In[83]:


raw_dataset.take(1)


# In[84]:


parsed_dataset.take(1)


# In[86]:


preprocessed_reviews.take(5)


# In[87]:


sample = preprocessed_reviews.take(1)


# In[89]:


print(sample)
print(type(sample[0][0]))


# In[ ]:





# In[18]:


#Note: this does NOT stop the kernel
sc.stop


# In[ ]:




