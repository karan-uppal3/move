import os
import json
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
    # "msmarco_distillation_simlm_rescored_reranked_min15",
    # "nq_cocondensor_hn_mine_reranked_min15",
    # "nli_simcse_50negs_fixed",
    # "reddit_triples",
    # "medi_sts_wiki_rephrasal",
    # "medi_sts_stackexchange_dupe",
    # "medi_sts_flickr_sampled",
    # "medi_supernli_sampled",
    # "hotpotqa_hn_mine_shuffled",
    # "fever_hn_mine"
]
PAD_ID = 30002
CLS_ID = 30001

def create_memmap(tokenize_path, mode, max_len):
    json_path = os.path.join(tokenize_path, f"{mode}.jsonl")
    data = {}
    max_id = 0
    with open(json_path) as f:
        for line in f:
            itm = json.loads(line)
            data[itm['id']] = itm['ids']
            max_id = max(max_id, int(itm['id']))
    print(f'{json_path} loaded.')
    
    ids_memmap_path = os.path.join(tokenize_path, f"{mode}.ids.train.memmap")
    ids_memmap = np.memmap(ids_memmap_path, dtype=np.int32, mode='w+', shape=(max_id + 1, max_len))

    attn_memmap_path = os.path.join(tokenize_path, f"{mode}.attn.train.memmap")
    attn_memmap = np.memmap(attn_memmap_path, dtype=np.int32, mode='w+', shape=(max_id + 1, max_len))

    print(ids_memmap.shape)

    for key, value in data.items():
        input_ids = np.concatenate(([CLS_ID], value[:max_len - 1]))
        attn_mask = np.ones(len(input_ids), dtype=np.int32)

        ids_memmap[int(key)] = np.pad(input_ids, (0, max_len - len(input_ids)), constant_values=PAD_ID)
        attn_memmap[int(key)] = np.pad(attn_mask, (0, max_len - len(attn_mask)), constant_values=0)

    ids_memmap.flush()
    attn_memmap.flush()
    return max_id + 1


if __name__ == "__main__":

    dataset_info = {}

    for dataset in DATASETS:
        print(f"Creating queries memmap for {dataset}...")
        query_nums = create_memmap(
            tokenize_path = os.path.join(DIR, dataset, "tokenize_30k"), 
            mode = "query", 
            max_len = 256
        )
        print(f"Creating collection memmap for {dataset}...")
        corpus_nums = create_memmap(
            tokenize_path = os.path.join(DIR, dataset, "tokenize_30k"), 
            mode = "corpus", 
            max_len = 256
        )
        dataset_info[dataset] = {
            "max_query_len" : 256,
            "max_pas_len" : 256,
            "max_queries" : query_nums,
            "max_passages" : corpus_nums
        }

    with open("dataset_info.json", "w") as f:
        json.dump(dataset_info, f, indent=4)