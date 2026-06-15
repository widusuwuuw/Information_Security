#!/usr/bin/env bash
set -e

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

python scripts/prepare_dataset.py

python scripts/train_qwen_lora_sft.py \
  --model-name Qwen/Qwen2.5-0.5B-Instruct \
  --max-length 768 \
  --epochs 5 \
  --batch-size 1 \
  --gradient-accumulation-steps 8 \
  --learning-rate 2e-4 \
  --output-dir outputs/qwen-shipqa-lora
