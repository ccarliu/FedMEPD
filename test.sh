#!/usr/bin/env bash
set -eu
data=${1:?Usage: bash test.sh DATA_ROOT YEAR SITE CHECKPOINT}
year=${2:?Choose BRATS2018 or BRATS2020}
site=${3:?Choose 0 for the server or 1 through 8 for a client}
weights=${4:?Provide the validation-selected checkpoint from the new run}
case "$site" in
    0) fl=0 ;;
    [1-8]) fl=1 ;;
    *) echo "Invalid site" >&2; exit 1 ;;
esac
python3 LC_RF_inference.py --datapath "$data" --dataname "$year" \
    --resume_path "$weights" --setting_options c8 --gpus 1 --fl "$fl" --maskid "$site"
