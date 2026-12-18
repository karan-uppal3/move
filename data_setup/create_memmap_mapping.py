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

def token_mapping(tokenmonster_tok_id, tokenmonster_attn_mask, length):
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
    bert_tok_id = np.array(bert_tok_id[:length], dtype=np.int32)
    bert_attn_mask = np.array(bert_attn_mask[:length], dtype=np.int8)
    hash_ids = np.array(hash_ids[:length], dtype=np.int32)  # CLS as group 0
    return bert_tok_id, bert_attn_mask, hash_ids


def create_memmap(orig_path, tokenize_path, mode, max_len, max_num, max_len_orig, max_num_orig):

    ids_memmap_path = os.path.join(tokenize_path, f"{mode}.ids.train.memmap")
    ids_memmap = np.memmap(ids_memmap_path, dtype=np.int32, mode='w+', shape=(max_num, max_len))

    attn_memmap_path = os.path.join(tokenize_path, f"{mode}.attn.train.memmap")
    attn_memmap = np.memmap(attn_memmap_path, dtype=np.int32, mode='w+', shape=(max_num, max_len))

    hash_ids_memmap_path = os.path.join(tokenize_path, f"{mode}.hash_ids.train.memmap")
    hash_ids_memmap = np.memmap(hash_ids_memmap_path, dtype=np.int32, mode='w+', shape=(max_num, max_len))

    orig_ids_memmap_path = os.path.join(orig_path, f"{mode}.ids.train.memmap")
    orig_ids_memmap = np.memmap(orig_ids_memmap_path, dtype=np.int32, mode='r', shape=(max_num_orig, max_len_orig))
    orig_attn_memmap_path = os.path.join(orig_path, f"{mode}.attn.train.memmap")
    orig_attn_memmap = np.memmap(orig_attn_memmap_path, dtype=np.int32, mode='r', shape=(max_num_orig, max_len_orig))

    for i in tqdm(range(max_num), desc=f"Writing {mode} memmap"):
        if orig_ids_memmap[i][0] == 0:
            continue
        tokenmonster_tok_id = orig_ids_memmap[i]
        tokenmonster_attn_mask = orig_attn_memmap[i]
        bert_tok_id, bert_attn_mask, hash_ids = token_mapping(tokenmonster_tok_id, tokenmonster_attn_mask, max_len)
        ids_memmap[i] = np.pad(bert_tok_id, (0, max_len - len(bert_tok_id)), constant_values=PAD_ID_ORIG)
        attn_memmap[i] = np.pad(bert_attn_mask, (0, max_len - len(bert_attn_mask)), constant_values=0)
        hash_ids_memmap[i] = np.pad(hash_ids, (0, max_len - len(hash_ids)), constant_values=PAD_ID_MAP)

    ids_memmap.flush()
    attn_memmap.flush()
    hash_ids_memmap.flush()


if __name__ == "__main__":
    with open("dataset_info.json") as f:
        dataset_info = json.load(f)

    with open("dataset_info_30k-1M.json") as f:
        dataset_info_orig = json.load(f)

    DIR = os.path.join(DATA_DIR, "NomicEmbedFullDataset")
    TOKDIR = "tokenize_30k-1M"
    ORIGDIR = "tokenize_1M"

    for dataset, info in dataset_info.items():
        if not os.path.exists(os.path.join(DIR, dataset, TOKDIR)):
            os.makedirs(os.path.join(DIR, dataset, TOKDIR))
        print(f"Creating queries memmap for {dataset}...")
        create_memmap(
            orig_path = os.path.join(DIR, dataset, ORIGDIR),
            tokenize_path = os.path.join(DIR, dataset, TOKDIR), 
            mode = "query", 
            max_len = info["max_query_len"],
            max_num = info["max_queries"],
            max_len_orig = dataset_info_orig[dataset]["max_query_len"],
            max_num_orig = dataset_info_orig[dataset]["max_queries"]
        )
        print(f"Creating collection memmap for {dataset}...")
        create_memmap(
            orig_path = os.path.join(DIR, dataset, ORIGDIR),
            tokenize_path = os.path.join(DIR, dataset, TOKDIR), 
            mode = "corpus", 
            max_len = info["max_pas_len"],
            max_num = info["max_passages"],
            max_len_orig = dataset_info_orig[dataset]["max_pas_len"],
            max_num_orig = dataset_info_orig[dataset]["max_passages"]
        )