#!/usr/bin/env bash
set -euo pipefail

CONFIG="${CONFIG:-arguments/MeetingRoom/PourHotWater.py}"
SCENE_NAME="${SCENE_NAME:-$(basename "${CONFIG%.py}")}"
MODEL_PATH="${MODEL_PATH:-output/${SCENE_NAME}}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

python metrics.py \
    --model_paths "${MODEL_PATH}" \
    "$@"
