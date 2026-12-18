#!/bin/bash

# Put the pip-installed CUDA NVRTC library on the loader path, if it is installed
NVRTC_LIB="$(python3 -c 'import os, nvidia.cuda_nvrtc as m; print(os.path.join(list(m.__path__)[0], "lib"))' 2>/dev/null || true)"
if [ -n "$NVRTC_LIB" ]; then export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$NVRTC_LIB"; fi
EXP_NAME="${EXP_NAME:-moebert_base-500_NEFD-scratch_30k-100k_d70}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
export DATA_DIR="${DATA_DIR:-$SCRIPT_DIR/data}"
EXP_DIR="${EXP_DIR:-$DATA_DIR/external_data_exp}"

python3 mteb_eval.py \
--batch_size 1024 \
--load_model "$EXP_DIR/$EXP_NAME/stage2/epoch_1_unwrapped.pt" \
--embedding_dim 768 \
--max_orig_positional_len 2048 \
--vocab_size 30003 \
--hidden_size 768 \
--num_hidden_layers 6 \
--num_attention_heads 12 \
--pad_token_id 30002 \
--intermediate_size 3072 \
--intermediate_size_expert 70 \
--num_expert_heads 0 \
--hidden_act gelu \
--token_moe True \
--moe_type hash \
--hash_list_path $DATA_DIR/NomicEmbedFullDataset/hash_lists/balance_hash_bucket_500_100k.pkl \
--topk 1 \
--num_experts 500 \
--num_sparse_layers 3 \
--mean_pooling True \
--output_dir "$EXP_DIR/$EXP_NAME/eval"