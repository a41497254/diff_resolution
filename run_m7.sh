#!/usr/bin/env bash
set -e
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate GMoE
cd "$(dirname "$0")"

echo "=== MaiLiao_7 / coupled multi-head ==="
python train.py --domains MaiLiao_7 --exp m7 "$@"
