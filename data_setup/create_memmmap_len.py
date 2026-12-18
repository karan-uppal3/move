import os
import json
import pickle
import numpy as np
from tqdm import tqdm

PAD_ID_ORIG = 30002
PAD_ID_MAP = 1000002

DATA_DIR = os.environ.get("DATA_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))

with open(os.path.join(DATA_DIR, "mteb_training_collection_bm25/mapping/mapping_30k_1M.json"), "r") as f:
    mapping = json.load(f)

def token_mapping(tokenmonster_tok_id, tokenmonster_attn_mask):
    bert_tok_id, bert_attn_mask, hash_ids = [], [], []
    for tok_id, attn_mask in zip(tokenmonster_tok_id, tokenmonster_attn_mask):
        mapped_tokens = mapping.get(str(tok_id), {}).get('bert_tok_id', [])
        num_tokens = len(mapped_tokens)
        if num_tokens > 0:
            if tok_id == PAD_ID_MAP:
                bert_tok_id.extend([PAD_ID_ORIG])
                bert_attn_mask.extend([0])
                hash_ids.extend([PAD_ID_MAP])
                break
            else:
                bert_tok_id.extend(mapped_tokens)
                bert_attn_mask.extend([attn_mask] * num_tokens)
                hash_ids.extend([tok_id] * num_tokens)
    bert_tok_id = np.array(bert_tok_id, dtype=np.int32)
    bert_attn_mask = np.array(bert_attn_mask, dtype=np.int8)
    hash_ids = np.array(hash_ids, dtype=np.int32)  # CLS as group 0
    return bert_tok_id, bert_attn_mask, hash_ids


def create_memmap(orig_path, tokenize_path, mode, max_len_orig, max_num_orig):

    orig_ids_memmap_path = os.path.join(orig_path, f"{mode}.ids.train.memmap")
    orig_ids_memmap = np.memmap(orig_ids_memmap_path, dtype=np.int32, mode='r', shape=(max_num_orig, max_len_orig))
    orig_attn_memmap_path = os.path.join(orig_path, f"{mode}.attn.train.memmap")
    orig_attn_memmap = np.memmap(orig_attn_memmap_path, dtype=np.int32, mode='r', shape=(max_num_orig, max_len_orig))

    max_len = 5

    for i in tqdm(range(max_num_orig), desc=f"Writing {mode} memmap"):
        if orig_ids_memmap[i][0] == 0:
            continue
        tokenmonster_tok_id = orig_ids_memmap[i]
        tokenmonster_attn_mask = orig_attn_memmap[i]
        bert_tok_id, bert_attn_mask, hash_ids = token_mapping(tokenmonster_tok_id, tokenmonster_attn_mask)
        max_len = max(max_len, len(bert_tok_id))

    return max_len


if __name__ == "__main__":

    dataset_info = {}

    with open("dataset_info.json") as f:
        dataset_info_orig = json.load(f)

    DIR = os.path.join(DATA_DIR, "NomicEmbedFullDataset")
    TOKDIR = "tokenize_30k-1M"
    ORIGDIR = "tokenize_1M"

    for dataset, info in dataset_info_orig.items():
        if not os.path.exists(os.path.join(DIR, dataset, TOKDIR)):
            os.makedirs(os.path.join(DIR, dataset, TOKDIR))
        print(f"Creating queries memmap for {dataset}...")
        query_max_len = create_memmap(
            orig_path = os.path.join(DIR, dataset, ORIGDIR),
            tokenize_path = os.path.join(DIR, dataset, TOKDIR), 
            mode = "query",
            max_len_orig = dataset_info_orig[dataset]["max_query_len"],
            max_num_orig = dataset_info_orig[dataset]["max_queries"]
        )
        print(f"Max length for {dataset} queries: {query_max_len}")
        print(f"Creating collection memmap for {dataset}...")
        corpus_max_len = create_memmap(
            orig_path = os.path.join(DIR, dataset, ORIGDIR),
            tokenize_path = os.path.join(DIR, dataset, TOKDIR), 
            mode = "corpus",
            max_len_orig = dataset_info_orig[dataset]["max_pas_len"],
            max_num_orig = dataset_info_orig[dataset]["max_passages"]
        )
        print(f"Max length for {dataset} collection: {corpus_max_len}")
        dataset_info[dataset] = {
            "max_query_len": query_max_len,
            "max_queries": dataset_info_orig[dataset]["max_queries"],
            "max_pas_len": corpus_max_len,
            "max_passages": dataset_info_orig[dataset]["max_passages"]
        }

    with open("dataset_info_30k-1M.json", "w") as f:
        json.dump(dataset_info, f)