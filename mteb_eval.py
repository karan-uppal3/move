import os
import mteb
import json
import torch
import tokenmonster
import numpy as np
import pandas as pd
import torch.nn as nn

from tqdm import tqdm
from utils import args_parser
from datasets import load_dataset
from transformers import BertTokenizer
from model import CustomEmbeddingEncoder
from mteb.encoder_interface import PromptType

os.environ["HF_DATASETS_TRUST_REMOTE_CODE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "true"
CLS_ID = 200001
PAD_ID_LV = 200002
PAD_ID_SV = 5002
MAX_LEN_LV = 256
MAX_LEN_SV = 1962

DATA_DIR = os.environ.get("DATA_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
TOKENIZER_PATH = os.environ.get("TOKENIZER_PATH", os.path.join(DATA_DIR, "C4_dataset/c4_200k_wCLS-PAD.vocab"))
MAPPING_PATH = os.environ.get("MAPPING_PATH", os.path.join(DATA_DIR, "mteb_training_collection_bm25/mapping/mapping_5k_200k.json"))

def tokenization(tokenizer, sentence):
    tokenized_sentence = tokenizer.tokenize(sentence)
    tokenized_sentence = [int(tok) for tok in tokenized_sentence]

    input_ids = np.concatenate(([CLS_ID], tokenized_sentence[:MAX_LEN_LV - 1]))
    attn_mask = np.ones(len(input_ids), dtype=np.int32)

    input_ids = np.pad(input_ids, (0, MAX_LEN_LV - len(input_ids)), constant_values=PAD_ID_LV)
    attn_mask = np.pad(attn_mask, (0, MAX_LEN_LV - len(attn_mask)), constant_values=0)

    return input_ids, attn_mask


class SiameseEncoder(nn.Module):
    def __init__(self, embedding_dim, **kwargs):
        super(SiameseEncoder, self).__init__()
        self.embedding = CustomEmbeddingEncoder(embedding_dim, **kwargs)

    def forward(self, input_ids, attention_mask, router_labels, mean_pooling = True, **kwargs):
        embeddings, _ = self.embedding(
            input_ids, 
            attention_mask, 
            router_labels = router_labels,
            mean_pooling = mean_pooling
        )
        return embeddings

class CustomEvaluatorModel(nn.Module):
    def __init__(self, model_path, **kwargs):
        super(CustomEvaluatorModel, self).__init__()
        self.model = SiameseEncoder(**kwargs)
        checkpoint = torch.load(model_path)
        model_state_dict = {k.replace('module.', ''): v for k, v in checkpoint.items()}
        self.model.load_state_dict(model_state_dict)
        print(self.model)
        self.tokenizer = tokenmonster.load(TOKENIZER_PATH)
        with open(MAPPING_PATH, "r") as f:
            self.mapping = json.load(f)
        self.gpu_count = torch.cuda.device_count()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.eval()
        self.model.cuda()

        if self.gpu_count > 1:
            self.model = torch.nn.DataParallel(self.model)

    def token_mapping(self, tokenmonster_tok_id, tokenmonster_attn_mask, length):
        bert_tok_id, bert_attn_mask, hash_ids = [], [], []
        for tok_id, attn_mask in zip(tokenmonster_tok_id, tokenmonster_attn_mask):
            mapped_tokens = self.mapping.get(str(tok_id), {}).get('bert_tok_id', [])
            num_tokens = len(mapped_tokens)
            if num_tokens > 0:
                bert_tok_id.extend(mapped_tokens)
                bert_attn_mask.extend([attn_mask] * num_tokens)
                hash_ids.extend([tok_id] * num_tokens)
        bert_tok_id = np.array(bert_tok_id[:length], dtype=np.int32)
        bert_attn_mask = np.array(bert_attn_mask[:length], dtype=np.int8)
        hash_ids = np.array(hash_ids[:length], dtype=np.int32)  # CLS as group 0
        return bert_tok_id, bert_attn_mask, hash_ids

    @torch.no_grad()
    def encode(
        self,
        sentences: list[str],
        task_name: str,
        prompt_type: PromptType | None = None,
        batch_size = 512,
        **kwargs,
    ) -> np.ndarray:

        if self.gpu_count > 1:
            batch_size *= self.gpu_count

        all_embeddings = []
        if prompt_type == "query":
            sentences = [f"search_query: {sentence}" for sentence in sentences]
        else:
            sentences = [f"search_document: {sentence}" for sentence in sentences]
        for start_index in tqdm(range(0, len(sentences), batch_size), desc="Batches", disable=len(sentences)<512):
            sentences_batch = sentences[start_index:start_index+batch_size]
            input_ids = []
            attention_mask = []
            hash_ids = []
            for sentence in sentences_batch:
                ids, attn_mask = tokenization(self.tokenizer, sentence)
                ids, attn_mask, hash_id = self.token_mapping(ids, attn_mask, MAX_LEN_LV)
                input_ids.append(np.pad(ids, (0, MAX_LEN_LV - len(ids)), constant_values=PAD_ID_SV))
                attention_mask.append(np.pad(attn_mask, (0, MAX_LEN_LV - len(attn_mask)), constant_values=0))
                hash_ids.append(np.pad(hash_id, (0, MAX_LEN_LV - len(hash_id)), constant_values=PAD_ID_LV))
            input_ids = torch.from_numpy(np.array(input_ids))
            attention_mask = torch.from_numpy(np.array(attention_mask))
            hash_ids = torch.from_numpy(np.array(hash_ids))
            all_embeddings.append(self.model(
                input_ids = input_ids.to(self.device),
                attention_mask = attention_mask.to(self.device),
                router_labels = hash_ids.to(self.device),
                mean_pooling = True
            ).cpu().to(torch.float32).numpy())
        all_embeddings = np.concatenate(all_embeddings, axis=0)
        return all_embeddings


def main():

    args = args_parser()

    model = CustomEvaluatorModel( 
        model_path = args.load_model,
        embedding_dim = args.embedding_dim,
        max_orig_positional_len = args.max_orig_positional_len,
        vocab_size = args.vocab_size,
        hidden_size = args.hidden_size,
        num_hidden_layers = args.num_hidden_layers,
        num_attention_heads = args.num_attention_heads,
        pad_token_id = args.pad_token_id,
        intermediate_size = args.intermediate_size,
        intermediate_size_expert = args.intermediate_size_expert,
        num_expert_heads = args.num_expert_heads,
        hidden_act = args.hidden_act,
        token_moe = args.token_moe,
        moe_type = args.moe_type,
        topk = args.topk,
        hash_list_path = args.hash_list_path,
        num_experts = args.num_experts,
        num_sparse_layers = args.num_sparse_layers
    )

    tasks = mteb.get_tasks(task_types=["Retrieval"], languages=["eng"])
    tasks = mteb.get_tasks(
        tasks=[
            "ArguAna", "ClimateFEVER", "DBPedia", "FEVER", "FiQA2018", "HotpotQA", "MSMARCO", 
            "NFCorpus", "NQ", "QuoraRetrieval", "SCIDOCS", "SciFact", "Touche2020", "TRECCOVID"
        ], languages=["eng"])
    paths = [tasks[i].metadata.dataset["path"] for i in range(len(tasks))]
    valid_tasks = []
    for task in tasks:
        path = task.metadata.dataset["path"]
        try:
            dataset = load_dataset(path, trust_remote_code=True)["test"]
            valid_tasks.append(task)
        except:
            continue
    valid_tasks = type(tasks)(valid_tasks)

    evaluation = mteb.MTEB(tasks=valid_tasks)
    evaluation.run(
        model,
        eval_splits=["test"],
        save_predictions=True,
        output_folder=args.output_dir,
        batch_size=args.batch_size,
    )


if __name__ == '__main__':
    main()