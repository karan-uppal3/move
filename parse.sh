#!/bin/bash

EXP_NAME="${EXP_NAME:-moebert_base-1_NEFD-scratch_XV-30k}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
export DATA_DIR="${DATA_DIR:-$SCRIPT_DIR/data}"
EXP_DIR="${EXP_DIR:-$DATA_DIR/external_data_exp}"
RESULTS_DIR="$EXP_DIR/$EXP_NAME/eval/no_model_name_available/no_revision_available"

python3 result_parser.py \
--folder_path "$RESULTS_DIR" \
--output_csv_path "$RESULTS_DIR/output.csv"