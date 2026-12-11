#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-}"
OUTPUT_ROOT="${OUTPUT_ROOT:-output}"
RESOLUTION="${RESOLUTION:--1}"
GPU="${GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
PORT_BASE="${PORT_BASE:-6002}"
PORT="$((PORT_BASE + GPU))"

if [[ -z "${DATA_ROOT}" ]]; then
    echo "Usage: DATA_ROOT=/path/to/DTG_dataset scripts/train_all.sh"
    exit 1
fi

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

resolve_scene_path() {
    local dataset="$1"
    local scene="$2"

    if [[ -d "${DATA_ROOT}/${dataset}/${scene}" ]]; then
        printf '%s\n' "${DATA_ROOT}/${dataset}/${scene}"
    elif [[ -d "${DATA_ROOT}/${scene}" ]]; then
        printf '%s\n' "${DATA_ROOT}/${scene}"
    else
        printf '%s\n' "${DATA_ROOT}/${dataset}/${scene}"
    fi
}

for item in "${SCENES[@]}"; do
    dataset="${item%%:*}"
    scene="${item##*:}"
    config="arguments/${dataset}/${scene}.py"
    data_path="$(resolve_scene_path "${dataset}" "${scene}")"
    model_path="${OUTPUT_ROOT}/${dataset}/${scene}"

    echo "Training ${dataset}/${scene}"
    python train.py \
        --source_path "${data_path}" \
        --model_path "${model_path}" \
        --configs "${config}" \
        --expname "${dataset}/${scene}" \
        --port "${PORT}" \
        -r "${RESOLUTION}" \
        "$@"
done
