#!/usr/bin/env bash
set -euo pipefail

CONFIG="${CONFIG:-arguments/MeetingRoom/PourHotWater.py}"
DATA_PATH="${DATA_PATH:-}"
SCENE_NAME="${SCENE_NAME:-$(basename "${CONFIG%.py}")}"
MODEL_PATH="${MODEL_PATH:-output/${SCENE_NAME}}"
EXP_NAME="${EXP_NAME:-${SCENE_NAME}}"

if [[ -z "${DATA_PATH}" ]]; then
    echo "Usage: DATA_PATH=/path/to/scene CONFIG=arguments/MeetingRoom/PourHotWater.py scripts/train.sh"
    exit 1
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

python train.py \
    --source_path "${DATA_PATH}" \
    --model_path "${MODEL_PATH}" \
    --configs "${CONFIG}" \
    --expname "${EXP_NAME}" \
    "$@"
