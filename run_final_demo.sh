#!/usr/bin/env bash
set -e

python scripts/prepare_dataset.py
python scripts/train_retrieval_baseline.py
python scripts/chat_retrieval_baseline.py
