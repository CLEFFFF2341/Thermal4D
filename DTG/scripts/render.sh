#!/usr/bin/env bash
set -euo pipefail

CONFIG="${CONFIG:-arguments/MeetingRoom/PourHotWater.py}"
SCENE_NAME="${SCENE_NAME:-$(basename "${CONFIG%.py}")}"
MODEL_PATH="${MODEL_PATH:-output/${SCENE_NAME}}"
ITERATION="${ITERATION:--1}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

python render.py \
    --model_path "${MODEL_PATH}" \
    --configs "${CONFIG}" \
    --iteration "${ITERATION}" \
    --skip_train \
    "$@"
