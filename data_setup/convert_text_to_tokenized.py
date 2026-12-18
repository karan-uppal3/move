import os
import json
import argparse
import tokenmonster
import numpy as np
from tqdm import tqdm

DATA_DIR = os.environ.get("DATA_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
DIR = os.path.join(DATA_DIR, "NomicEmbedFullDataset")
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

def tokenize_file(tokenizer, input_file, output_file, key):
    total_size = sum(1 for _ in open(input_file))
    with open(output_file, 'w') as outFile:
        for line in tqdm(open(input_file), total=total_size,
                desc=f"Tokenize: {os.path.basename(input_file)}"):
            data = json.loads(line)
            text = data[key]
            ids = tokenizer.tokenize(text)
            ids = [int(i) for i in ids]
            outFile.write(json.dumps(
                {"id":data["id"], "ids":ids}
            ))
            outFile.write("\n")

if __name__ == "__main__":
    
    for dataset in DATASETS:

        output_dir = os.path.join(DIR, dataset, "tokenize_1M")
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        tokenizer = tokenmonster.load(os.path.join(DATA_DIR, "C4_dataset/c4_1M_wCLS-PAD.vocab"))

        input_file = os.path.join(DIR, dataset, "query.jsonl")
        output_file = os.path.join(output_dir, "query.jsonl")
        tokenize_file(tokenizer, input_file, output_file, "query")

        input_file = os.path.join(DIR, dataset, "corpus.jsonl")
        output_file = os.path.join(output_dir, "corpus.jsonl")
        tokenize_file(tokenizer, input_file, output_file, "document")