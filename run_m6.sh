#!/usr/bin/env bash
set -e
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate GMoE
cd "$(dirname "$0")"

for MODE in rgb hsi both; do
  echo "=== MaiLiao_6 / mode=$MODE ==="
  python train.py --domains MaiLiao_6 --mode "$MODE" --exp "m6_${MODE}" "$@"
done
