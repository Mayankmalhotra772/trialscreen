#!/usr/bin/env bash
# Fetch the two public datasets into data/raw/:
#   - TREC Clinical Trials 2021 patients + candidate trials (from the TrialGPT repository)
#   - ncbi/TrialGPT-Criterion-Annotations (expert criterion labels, Hugging Face)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

git clone -q --depth 1 https://github.com/ncbi-nlp/TrialGPT.git "$tmp/TrialGPT"
rm -rf data/raw/trec_2021
cp -r "$tmp/TrialGPT/dataset/trec_2021" data/raw/trec_2021

curl -fsSL -o data/raw/criterion_annotations.parquet \
  https://huggingface.co/datasets/ncbi/TrialGPT-Criterion-Annotations/resolve/main/data/train-00000-of-00001.parquet

echo "data/raw is ready"
