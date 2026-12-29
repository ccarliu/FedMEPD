#!/usr/bin/env bash
set -eu
data=${1:?Usage: bash run.sh DATA_ROOT [BRATS2018|BRATS2020] [RUN_NAME]}
year=${2:-BRATS2018}
run=${3:-${year}_c8_622}
if [ -e "./results/$run" ]; then
    echo "Use a new RUN_NAME to keep existing results separate." >&2
    exit 1
fi
python3 -u fl_train_clsPasData_async.py --client_num 8 --pretrain 30 --gpus 1,2,3,0 \
    --c_rounds 1000 --eval 30 --datapath "$data" --dataname "$year" \
    --setting_options c8 --version "$run" --resume 0
