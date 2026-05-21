#!/usr/bin/env bash
set -e
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate GMoE
cd "$(dirname "$0")"

for MODE in rgb hsi both; do
  echo "=== MaiLiao_5 / mode=$MODE ==="
  python train.py --domains MaiLiao_5 --mode "$MODE" --exp "m5_${MODE}" "$@"
done
