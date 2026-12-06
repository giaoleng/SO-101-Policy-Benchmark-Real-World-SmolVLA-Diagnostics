#!/usr/bin/env bash
# ACT 统一训练入口（Python 包装器调用此脚本）。
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh" "$@"
so101_required_environment
so101_private_defaults

so101_execute lerobot-train \
  "--dataset.repo_id=${DATASET_REPO_ID}" \
  "--dataset.root=${DATASET_ROOT}" \
  "--policy.type=act" \
  "--policy.device=cuda" \
  "--policy.push_to_hub=false" \
  "--output_dir=${OUTPUT_DIR:-${SO101_REPO_ROOT}/outputs/train/act}" \
  "--job_name=${JOB_NAME:-so101_act}" \
  "--steps=${TRAIN_STEPS:-30000}" \
  "--batch_size=${BATCH_SIZE:-64}" \
  "--policy.chunk_size=10" \
  "--policy.n_action_steps=10" \
  "--policy.optimizer_lr=1e-4" \
  "--policy.optimizer_lr_backbone=1e-4" \
  "--seed=${TRAIN_SEED:-42}" \
  "${SO101_EXTRA_ARGS[@]}"
