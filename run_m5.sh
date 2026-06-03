#!/usr/bin/env bash
set -e
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate GMoE
cd "$(dirname "$0")"

echo "=== MaiLiao_5 / coupled multi-head ==="
python train.py --domains MaiLiao_5 --exp m5 "$@"
