#!/usr/bin/env bash
set -e
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate GMoE
cd "$(dirname "$0")"

echo "=== MaiLiao_6 / coupled multi-head ==="
python train.py --domains MaiLiao_6 --exp m6 "$@"
