#!/usr/bin/env bash
set -euo pipefail

# Supply --data_dir, --audio_root_a and --audio_root_b on the command line.
# Override model, output, validation and distributed settings as needed.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
torchrun --nproc_per_node="${NPROC_PER_NODE:-1}" \
  --master_port="${MASTER_PORT:-29500}" train.py \
  --model_path "${MODEL_PATH:-Qwen/Qwen3-ASR-1.7B}" \
  --output_dir "${OUTPUT_DIR:-./dual-channel-asr-out}" \
  --data_version nonstreaming \
  --disable_events \
  --batch_size 1 \
  --grad_acc 4 \
  --lr 2e-5 \
  --epochs 4 \
  "$@"
