#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
export DATA_DIR="${DATA_DIR:-$SCRIPT_DIR/../data}"
DIR="$DATA_DIR/NomicEmbedFullDatasetProcessed"

mkdir -p $DIR

pip install nomic
: "${NOMIC_API_KEY:?Set NOMIC_API_KEY to your Nomic API key}"
nomic login "$NOMIC_API_KEY"
python -c "from nomic import atlas; print(atlas._get_datastream_credentials(name='contrastors'))"

# Enter the R2 access key and secret key printed by the command above
aws configure

ENDPOINT_URL="https://9fa58365a1a3d032127970d0bd9a1290.r2.cloudflarestorage.com/"

aws s3 ls --endpoint-url=https://9fa58365a1a3d032127970d0bd9a1290.r2.cloudflarestorage.com/ s3://contrastive-index-filtered/

datasets_constrastive_index_filtered=(
    reddit_full
    amazon_reviews_full
    paq_full
    s2orc_citation_title_full
    s2orc_title_abstract_full
    s2orc_abstract_citation_full
    wikianswers_full
    wiki_title_body_full
    gooaq_full
    codesearch_full
    yahoo_title_answer_full
    agnews_full
    amazon_qa_full
    yahoo_qa_full
    yahoo_title_question_full
    ccnews_full
    npr_full
    eli5_full
    cnn_full
    stackexchange_question_question_full
    stackexchange_title_body_full
    stackexchange_body_body_full
    sentence_compression_full
    wikihow_full
    altlex_full
    quora_full
    simplewiki_full
    squad_full
)

for dataset in "${datasets_constrastive_index_filtered[@]}"
do
    echo "Downloading $dataset..."
    mkdir -p "$DIR/$dataset/raw"
    aws s3 cp --recursive --endpoint-url="$ENDPOINT_URL" "s3://contrastive-index-filtered/$dataset" "$DIR/$dataset/raw"
    echo "Downloaded $dataset."
done

echo "All datasets downloaded."
echo "Preprocessing datasets..."

python preprocess.py