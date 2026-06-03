#!/usr/bin/env bash
set -e
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate GMoE
cd "$(dirname "$0")"

echo "=== all (M5+M6+M7) / coupled multi-head / 5-fold CV ==="
python train.py --domains MaiLiao_5 MaiLiao_6 MaiLiao_7 --folds 5 --exp all_cv "$@"
