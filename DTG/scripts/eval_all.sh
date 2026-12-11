#!/usr/bin/env bash
set -euo pipefail

OUTPUT_ROOT="${OUTPUT_ROOT:-output}"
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

MODEL_PATHS=()

for item in "${SCENES[@]}"; do
    dataset="${item%%:*}"
    scene="${item##*:}"
    MODEL_PATHS+=("${OUTPUT_ROOT}/${dataset}/${scene}")
done

python metrics.py --model_paths "${MODEL_PATHS[@]}" "$@"
