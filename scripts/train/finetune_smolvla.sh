#!/usr/bin/env bash
# Finetune a *pre-downloaded* SmolVLA checkpoint. Intended for remote BitaHub GPU.
# SmolVLA's base weights may not be downloadable from BitaHub; supply a local path.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh" "$@"
so101_required_environment
so101_private_defaults

if [[ -z "${SMOLVLA_CHECKPOINT:-}" ]]; then
  echo 'Set SMOLVLA_CHECKPOINT to a local pretrained SmolVLA directory (e.g., /weights/smolvla_base).' >&2
  exit 2
fi
if [[ "$SO101_DRY_RUN" != 1 && ! -d "$SMOLVLA_CHECKPOINT" ]]; then
  echo "Missing pretrained directory: $SMOLVLA_CHECKPOINT" >&2
  exit 2
fi

cmd=(lerobot-train
  "--dataset.repo_id=${DATASET_REPO_ID}"
  "--dataset.root=${DATASET_ROOT}"
  "--policy.path=${SMOLVLA_CHECKPOINT}"
  "--policy.device=cuda"
  "--policy.push_to_hub=false"
  "--output_dir=${OUTPUT_DIR:-${SO101_REPO_ROOT}/outputs/train/smolvla}"
  "--job_name=${JOB_NAME:-so101_smolvla}"
  "--steps=${TRAIN_STEPS:-30000}"
  "--batch_size=${BATCH_SIZE:-64}"
  "--policy.chunk_size=10"
  "--policy.n_action_steps=10"
  "--policy.optimizer_lr=1e-4"
  "--policy.num_steps=10"
  "--seed=${TRAIN_SEED:-42}"
)
# 默认将双相机映射至基础模型的 camera1/camera2。
if [[ -z "${SMOLVLA_RENAME_MAP:-}" ]]; then
  if [[ "$SO101_DRY_RUN" == 1 ]]; then
    SMOLVLA_RENAME_MAP='{"observation.images.front":"observation.images.camera1","observation.images.wrist":"observation.images.camera2"}'
  else
    SMOLVLA_RENAME_MAP="$(python - "$DATASET_ROOT/meta/info.json" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as stream:
    features = json.load(stream)["features"]
pairs = (
    ("observation.images.front", "observation.images.wrist"),
    ("observation.images.top", "observation.images.wrist"),
    ("observation.image", "observation.wrist_image"),
)
matches = [pair for pair in pairs if set(pair) <= features.keys()]
if len(matches) != 1:
    raise SystemExit("无法唯一确定双相机特征，请显式提供 SMOLVLA_RENAME_MAP")
print(json.dumps(dict(zip(matches[0], ("observation.images.camera1", "observation.images.camera2")))))
PY
)"
  fi
fi
cmd+=("--rename_map=${SMOLVLA_RENAME_MAP}")
if [[ "$SO101_DRY_RUN" == 1 ]]; then
  so101_execute "${cmd[@]}" "${SO101_EXTRA_ARGS[@]}"
else
  so101_execute python "$SO101_REPO_ROOT/scripts/train/smolvla_two_camera.py" "${cmd[@]}" "${SO101_EXTRA_ARGS[@]}"
fi
