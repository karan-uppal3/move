<h1 align="center">MoVE <img src="assets/logo.png" alt="" height="30">: Mixture-of-Vocabulary-Experts for Improved Representation Learning</h1>

<p align="center"><a href="https://karanuppal.in/move/">Project page</a></p>

Code for training and evaluating MoVE text embedding models.

<p align="center">
  <img src="assets/overview.png" alt="The same input, &quot;Mercedes benz car show room&quot;, encoded three ways. A small 30k vocabulary splits it into 7 well-trained tokens. A large 500k vocabulary uses 3 tokens, but the rare ones are under-trained. MoVE also uses 3 tokens, each built by an expert from well-trained base embeddings." width="100%">
</p>

A large input vocabulary shortens sequences and can improve embedding quality, but most of its tokens are rare and stay under-trained unless there is a lot of training data. MoVE builds a large *routing vocabulary* (200k or 500k tokens) out of a small *base vocabulary* (30k):

1. Each routing-vocabulary token is split into the base-vocabulary tokens it is made of.
2. The embeddings of those base tokens go through one expert, chosen by the routing token.
3. The expert outputs are mean-pooled into a single embedding for the routing token.

Every routing token is assigned to an expert ahead of time with frequency-balanced hashing. After training, the routing-vocabulary embeddings can be computed once, offline, so inference costs no more than a plain embedding lookup.

Models are BERT encoders trained from scratch with a contrastive loss in two stages, as in Nomic Embed, and evaluated on MTEB.

## Setup

You need Python 3.10 or later and CUDA GPUs.

```bash
pip install accelerate transformers safetensors wandb numpy pandas tqdm datasets "torch<2.5" mteb==1.24.0 tokenmonster
wandb login            # training logs to Weights & Biases
```

`config.yaml` is the `accelerate` config. It is set up for one machine with 4 GPUs (`gpu_ids: 0,1,2,3`, `num_processes: 4`) and bf16. The paper's runs used 16 A100 40GB GPUs (see [Batch sizes](#batch-sizes)).

## Paths

All scripts read their data and write their outputs under one folder, `DATA_DIR`:

| Variable | Default | Used for |
|---|---|---|
| `DATA_DIR` | `./data` (inside the repo) | Datasets, vocabularies, mappings, hash lists, checkpoints |
| `EXP_DIR` | `$DATA_DIR/external_data_exp` | Checkpoints and eval results, one folder per experiment |
| `EXP_NAME` | set in each script | Experiment name |
| `MAPPING_PATH` | see [Choosing a configuration](#choosing-a-configuration) | The $V_l \to V_s$ mapping |
| `TOKENIZER_PATH` | `$DATA_DIR/C4_dataset/c4_200k_wCLS-PAD.vocab` | Routing-vocabulary tokenizer used by `mteb_eval.py` |

Example: `DATA_DIR=/path/to/data ./train.sh`. The shell scripts `cd` into the repo before they start, so they can be called from any folder. They also add the pip-installed CUDA NVRTC library to `LD_LIBRARY_PATH` when it is installed.

```
data/
├── C4_dataset/                         TokenMonster vocabularies trained on C4: c4_{30k,200k,500k,1M}_wCLS-PAD.vocab
├── mteb_training_collection_bm25/
│   └── mapping/                        mapping_<base>_<routing>.json
├── NomicEmbedFullDatasetProcessed/     raw stage 1 data (written by data_setup/setup.sh)
├── NomicEmbedFullDataset/              stage 1: weakly-supervised contrastive pretraining pairs
│   ├── <dataset>/qrels.tsv
│   ├── <dataset>/tokenize_<...>/       {query,corpus}.{ids,attn}.train.memmap
│   └── hash_lists/                     balance_hash_bucket_<K>_<routing>.pkl
├── NomicEmbedFTDataset/                stage 2: supervised finetuning data with hard negatives
│   └── <dataset>/tokenize_<...>/       memmaps + negatives.jsonl
└── external_data_exp/<EXP_NAME>/       stage1/, stage2/, eval/
```

The TokenMonster vocabularies and the mapping files are not built by anything in this repo. Copy them into `C4_dataset/` and `mteb_training_collection_bm25/mapping/` yourself.

## 1. Build the data

Both datasets come from Nomic Embed: stage 1 uses the 470M weakly-supervised contrastive pairs, and stage 2 uses the 1.6M supervised pairs with mined hard negatives. Skip this section if you already have `NomicEmbedFullDataset/` and `NomicEmbedFTDataset/`.

**Download the stage 1 pairs.** You need a Nomic API key.

```bash
NOMIC_API_KEY=<your key> data_setup/setup.sh
```

The script prints the R2 credentials for the `contrastors` datastream. Enter them when `aws configure` asks. It then downloads the 28 datasets into `NomicEmbedFullDatasetProcessed/` and turns each one into `query.jsonl`, `corpus.jsonl` and `qrels.tsv`. The later steps read from `NomicEmbedFullDataset/`, so rename or symlink the folder when the download is done.

**Tokenize and build the memmaps.** Run these from inside `data_setup/`: the `dataset_info*.json` files are read from and written to the current folder.

| Step | Script | What it does |
|---|---|---|
| a | `convert_text_to_tokenized.py` | Tokenizes the stage 1 pairs with a routing vocabulary |
| b | `create_memmap.py` | Turns the tokenized JSONL into fixed-length memmaps and writes `dataset_info.json` |
| c | `create_memmmap_len.py` | Finds the longest sequence after mapping to the base vocabulary |
| d | `create_memmap_mapping.py` | Optional: writes the mapped ids to disk ahead of time. Training does the mapping while it loads batches, so it doesn't need this |
| e | `finetuning_data.py` | Downloads `nomic-ai/nomic-embed-supervised-data`, adds the task prefixes (`search_query:`, `search_document:`, `classification:`, `clustering:`) and tokenizes it into `NomicEmbedFTDataset/` |

Each script sets its vocabulary file, `tokenize_*` folder name and pad and CLS ids in constants at the top. They are not consistent with each other (for example, step a writes `tokenize_1M` and `create_memmap.py` reads `tokenize_30k`). Set them to the routing vocabulary you are building before each run.

Copy the resulting `dataset_info` files into `nefd_dataset_info/`. That folder already has `pretrain_dataset_info_30k-{100k,200k,500k}.json` and `finetune_dataset_info_30k-{100k,200k,500k}.json`.

**Build the hash-balanced routing list.**

```bash
./create_hash_balance.sh
```

This counts how often each routing-vocabulary token appears across both stages. It then fills `--num_experts` buckets greedily, most frequent token first, so each expert sees about the same number of tokens. Tokens that never appear are assigned at random. The output is `NomicEmbedFullDataset/hash_lists/balance_hash_bucket_<K>_<vocab_size>.pkl`. Set `--vocab_size`, `--folder_name` and the output name to match the routing vocabulary. For the 500k vocabulary that is `--vocab_size 500003` and `tokenize_500k`.

## 2. Train

```bash
EXP_NAME=bert4l_30k-500k_k500_d470 ./train.sh
```

`train.sh` runs both stages with `accelerate launch --config_file=./config.yaml main.py`, for one epoch each, with AdamW, linear warmup and cosine decay:

1. **Stage 1** (`--do_pretrain`): trains on `NomicEmbedFullDataset/` and saves the `accelerate` state to `$EXP_DIR/$EXP_NAME/stage1/epoch_1.pt/`.
2. **Stage 2**: loads `stage1/epoch_1.pt/model.safetensors` and trains on `NomicEmbedFTDataset/`. It writes `stage2/epoch_1.pt/` and the plain weights `stage2/epoch_1_unwrapped.pt`, which the evaluation uses.

`python main.py --help` lists every option; the defaults are in `utils.py`.

### Choosing a configuration

As written, `train.sh` trains a 6-layer model with $K$ = 100 and $d_e$ = 814 on the 30k→500k vocabulary. That is not one of the paper's main configurations. To reproduce a model from Table 1, change these values in `CHANGE_ARGS`:

| Model | `--num_hidden_layers` | Routing vocab | `--num_experts` | `--intermediate_size_expert` | `--hash_list_path` |
|---|---|---|---|---|---|
| BERT-4L 30k→200k (500, 170) | 4 | 200k | 500 | 170 | `balance_hash_bucket_500_200k.pkl` |
| BERT-4L 30k→500k (500, 470) | 4 | 500k | 500 | 470 | `balance_hash_bucket_500_500k.pkl` |
| BERT-12L 30k→200k (500, 170) | 12 | 200k | 500 | 170 | `balance_hash_bucket_500_200k.pkl` |
| BERT-12L 30k→500k (500, 470) | 12 | 500k | 500 | 470 | `balance_hash_bucket_500_500k.pkl` |

All of them use `--vocab_size 30003 --pad_token_id 30002 --hidden_size 768 --num_attention_heads 12 --hidden_act gelu --mean_pooling True`.

The routing vocabulary has to be set in several places, and they must all agree:

- `train.sh`: `FOLDER_NAME` (`tokenize_200k` or `tokenize_500k`) and `STAGE1_INFO`/`STAGE2_INFO` (`nefd_dataset_info/*_30k-200k.json` or `*_30k-500k.json`)
- `data.py`: `MAPPING_PATH` (default `mapping_30k_500k.json`) and `PAD_ID_MAP`, which is the routing vocabulary size + 2 (`200002` or `500002`)

```bash
MAPPING_PATH=$PWD/data/mteb_training_collection_bm25/mapping/mapping_30k_200k.json ./train.sh
```

We treat $(K, d_e)$ as a parameter budget: $(|V_l| - |V_s|) \times d_e$, split across experts. These are the expert sizes:

| Routing vocab | K = 250 | K = 500 | K = 1000 | K = 2000 |
|---|---|---|---|---|
| 200k | 340 | 170 | 85 | 42 |
| 500k | 940 | 470 | 235 | 118 |

### Batch sizes

`--batch_size` is per GPU. The paper's settings are global, on 16 GPUs:

| Stage | Global | Learning rate | Warmup | `train.sh` (per GPU) |
|---|---|---|---|---|
| 1 | 4096 | 5e-5 | 2800 steps | 256 |
| 2 | 256 | 2e-5 | 400 steps | 16 |

The `train.sh` values give the paper's global batch only with 16 processes. With the 4-GPU `config.yaml`, use `--batch_size 1024` in `STAGE1` and `--batch_size 64` in `STAGE2` to keep the same global batch, if it fits in memory. In-batch negatives make the loss depend on the batch size.

## 3. Evaluate on MTEB

```bash
EXP_NAME=bert4l_30k-500k_k500_d470 \
TOKENIZER_PATH=$PWD/data/C4_dataset/c4_500k_wCLS-PAD.vocab \
MAPPING_PATH=$PWD/data/mteb_training_collection_bm25/mapping/mapping_30k_500k.json \
./eval.sh
```

`mteb_eval.py` loads `$EXP_DIR/$EXP_NAME/stage2/epoch_1_unwrapped.pt` and writes MTEB results to `$EXP_DIR/$EXP_NAME/eval/`. It adds the `search_query:` / `search_document:` prefixes to the input, and skips any task whose dataset fails to download.

Before you run it:

- The model options in `eval.sh` must match the ones you trained with: `--num_hidden_layers`, `--num_experts`, `--intermediate_size_expert`, `--hash_list_path` and `--max_orig_positional_len`.
- `TOKENIZER_PATH` and `MAPPING_PATH` must be the same routing vocabulary and mapping the model was trained with. The constants at the top of `mteb_eval.py` (`CLS_ID`, `PAD_ID_LV`, `PAD_ID_SV`) are set for the 200k vocabulary; for 500k, change them to `500001`, `500002` and `30002`.
- The script runs evaluation on the BEIR benchmark

## 4. Collect the results

```bash
EXP_NAME=bert4l_30k-500k_k500_d470 ./parse.sh
```

This collects nDCG, MRR, recall and precision at 1, 3, 5, 10 and 100 for each task into `$EXP_DIR/$EXP_NAME/eval/no_model_name_available/no_revision_available/output.csv`. The paper reports nDCG@10 for retrieval.

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{uppal2027move,
  title={MoVE: Mixture-of-Vocabulary-Experts for Improved Representation Learning},
  author={Karan Uppal and Nagarajan Natarajan and Manik Varma},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027}
}
```
