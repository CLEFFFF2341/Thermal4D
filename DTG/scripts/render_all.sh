#!/usr/bin/env bash
set -euo pipefail

OUTPUT_ROOT="${OUTPUT_ROOT:-output}"
ITERATION="${ITERATION:--1}"
GPU="${GPU:-${CUDA_VISIBLE_DEVICES:-0}}"

export CUDA_VISIBLE_DEVICES="${GPU}"

SCENES=(
    "MeetingRoom:Bacon"
    "MeetingRoom:Covers"
    "MeetingRoom:DeliverIcePacks"
    "MeetingRoom:HairDryer"
    "MeetingRoom:HairDryerDark"
    "MeetingRoom:IroningClothes"
    "MeetingRoom:LightTheCandles"
    "MeetingRoom:PourHotWater"
    "MeetingRoom:WhiteFoamCovers"
    "Lab:Heatingtable"
    "Lab:HotPressMachine"
    "Lab:Hotwind"
)

for item in "${SCENES[@]}"; do
    dataset="${item%%:*}"
    scene="${item##*:}"
    config="arguments/${dataset}/${scene}.py"
    model_path="${OUTPUT_ROOT}/${dataset}/${scene}"

    echo "Rendering ${dataset}/${scene}"
    python render.py \
        --model_path "${model_path}" \
        --configs "${config}" \
        --iteration "${ITERATION}" \
        --skip_train \
        "$@"
done
