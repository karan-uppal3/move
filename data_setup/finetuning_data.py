import os
import json
from tqdm import tqdm
import tokenmonster
from datasets import load_dataset

def add_prefix(dataset, is_query = False):
    if "msmarco" in dataset or "nq" in dataset or "hotpotqa" in dataset or "fever" in dataset:
        return "search_query:" if is_query else "search_document:"
    elif "sts" in dataset:
        return "classification:"
    else:
        return "clustering:"

DATA_DIR = os.environ.get("DATA_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
DIR = os.path.join(DATA_DIR, "NomicEmbedFTDataset")
DATASETS = [

    "msmarco_distillation_simlm_rescored_reranked_min15",
    "nq_cocondensor_hn_mine_reranked_min15",
    "hotpotqa_hn_mine_shuffled",
    "fever_hn_mine",

    "medi_sts_wiki_rephrasal",
    "medi_sts_stackexchange_dupe",
    "medi_sts_flickr_sampled",

    "nli_simcse_50negs_fixed",
    "reddit_triples",
    "medi_supernli_sampled",
]

def tokenize_file(ds, tokenizer, dataset, query_file, corpus_file, negatives_file):
    query_idx = 0
    corpus_idx = 0
    """Tokenizes the specified dataset and saves the tokenized output to files."""
    with open(query_file, 'w') as queryOutFile, \
         open(corpus_file, 'w') as corpusOutFile, \
         open(negatives_file, 'w') as negativesOutFile:
        for data in tqdm(ds[dataset], desc=f"Tokenizing {dataset}"):
            negatives_data = {}

            query_text = data["query"]
            query_text = add_prefix(dataset, is_query=True) + " " + query_text
            query_ids = tokenizer.tokenize(query_text)
            query_ids = [int(i) for i in query_ids]
            queryOutFile.write(json.dumps(
                {"id": query_idx, "ids": query_ids}
            ))
            queryOutFile.write("\n")
            negatives_data["query"] = query_idx
            query_idx += 1

            corpus_text = data["document"]
            corpus_text = add_prefix(dataset) + " " + corpus_text
            corpus_ids = tokenizer.tokenize(corpus_text)
            corpus_ids = [int(i) for i in corpus_ids]
            corpusOutFile.write(json.dumps(
                {"id": corpus_idx, "ids": corpus_ids}
            ))
            corpusOutFile.write("\n")
            negatives_data["corpus"] = corpus_idx
            corpus_idx += 1

            negatives_data["negative"] = []
            negatives_list = data["negative"]
            for negative_text in negatives_list:
                negative_text = add_prefix(dataset) + " " + negative_text
                negative_ids = tokenizer.tokenize(negative_text)
                negative_ids = [int(i) for i in negative_ids]
                negatives_data["negative"].append(corpus_idx)
                corpusOutFile.write(json.dumps(
                    {"id": corpus_idx, "ids": negative_ids}
                ))
                corpusOutFile.write("\n")
                corpus_idx += 1

            negativesOutFile.write(json.dumps(negatives_data))
            negativesOutFile.write("\n")


if __name__ == "__main__":

    ds = load_dataset("nomic-ai/nomic-embed-supervised-data")
    
    for dataset in DATASETS:

        output_dir = os.path.join(DIR, dataset, "tokenize_30k")
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        tokenizer = tokenmonster.load(os.path.join(DATA_DIR, "C4_dataset/c4_1M_wCLS-PAD.vocab"))

        query_file = os.path.join(output_dir, "query.jsonl")
        corpus_file = os.path.join(output_dir, "corpus.jsonl")
        negatives_file = os.path.join(output_dir, "negatives.jsonl")
        tokenize_file(ds, tokenizer, dataset, query_file, corpus_file, negatives_file)