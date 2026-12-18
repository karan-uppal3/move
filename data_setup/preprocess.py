import os
import gzip
import json
from tqdm import tqdm

DATA_DIR = os.environ.get("DATA_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
DIR = os.path.join(DATA_DIR, "NomicEmbedFullDatasetProcessed")
DATASETS = [
    "reddit_full",
    "amazon_reviews_full",
    "paq_full",
    "s2orc_citation_title_full",
    "s2orc_title_abstract_full",
    "s2orc_abstract_citation_full",
    "wikianswers_full",
    "wiki_title_body_full",
    "gooaq_full",
    "codesearch_full",
    "yahoo_title_answer_full",
    "agnews_full",
    "amazon_qa_full",
    "yahoo_qa_full",
    "yahoo_title_question_full",
    "ccnews_full",
    "npr_full",
    "eli5_full",
    "cnn_full",
    "stackexchange_question_question_full",
    "stackexchange_title_body_full",
    "stackexchange_body_body_full",
    "sentence_compression_full",
    "wikihow_full",
    "altlex_full",
    "quora_full",
    "simplewiki_full",
    "squad_full",
]

# list all files which start from shard-*
def list_shards(path):
    shards = []
    for root, dirs, files in os.walk(path):
        for file in files:
            if file.startswith("shard-") and file.endswith(".jsonl.gz"):
                shards.append(os.path.join(root, file))
    return shards

# Open a .jsonl.gz file and read the contents
def read_jsonl_gz(file_path):
    pairs = []
    with gzip.open(file_path, 'rt', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            query_key = "query" if "query" in data else "title"
            if "document" in data:
                corpus_key = "document"
            elif "pos" in data:
                corpus_key = "pos"
            elif "body" in data:
                corpus_key = "body"
            elif "text" in data:
                corpus_key = "text"
            pairs.append((data[query_key], data[corpus_key]))
    return pairs

# Write the pairs to a .jsonl file (query and corpus) and a qrels file
def process_dataset(dataset):
    path = os.path.join(DIR, dataset, "raw")
    shards = list_shards(path)
    idx = 0
    with open(os.path.join(DIR, dataset, "query.jsonl"), 'w') as query_file, \
         open(os.path.join(DIR, dataset, "corpus.jsonl"), 'w') as corpus_file, \
         open(os.path.join(DIR, dataset, "qrels.tsv"), 'w') as qrels_file:
    
        for shard in tqdm(shards, desc=f"Processing {dataset}"):
            pairs = read_jsonl_gz(shard)
            for i, (query, document) in enumerate(pairs):
                query_data = {
                    "id" : idx,
                    "query" : query
                }
                corpus_data = {
                    "id" : idx+1,
                    "document" : document
                }
                query_file.write(json.dumps(query_data) + "\n")
                corpus_file.write(json.dumps(corpus_data) + "\n")
                qrels_file.write(f"{idx}\t{idx+1}\t1\n")
                idx += 2
    print(f"Finished processing {dataset}")

if __name__ == "__main__":
    for dataset in DATASETS:
        process_dataset(dataset)