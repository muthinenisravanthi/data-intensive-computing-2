# Data_Intensive_Computing_2

## Requirements
- libraries listed in `requirements.txt`
- Java 17 (to run pyspark locally)

## Script Instructions

Inside the folder `scripts` there are several scripts (Pass arguement -c if running on the cluster):
- run_part1.sh -d DATASET_LOCATION -sw STOPWORDS_LOCATION -o OUTPUT_FOLDER [-c]
- run_part2.sh -d DATASET_LOCATION -sw STOPWORDS_LOCATION -o OUTPUT_FOLDER [-c]

### Example cluster run:
- run_part1.sh -d hdfs:///dic_shared/amazon-reviews/full/reviews_devset.json -sw ./stopwords.txt -o results -c