# CLAUDE.md

Two-stream CNN for paired RGB + HSI plant disease classification. Based on Li et al. 2020 "Deep Feature Fusion via Two-Stream CNN for HSI Classification" (TGRS).

## Project goal

Adapt paper's two-stream architecture: one stream RGB, one stream HSI cube. POC on single domain first, later merge multi-domain with auto class alignment by name.

## Data

- Root: `D:\diff_resolution\output_dual_256` (WSL path `/mnt/d/diff_resolution/output_dual_256`)
- Domains: `MaiLiao_5` (175 pair, 6 cls), `MaiLiao_6` (323 pair, 6 cls), `MaiLiao_7` (571 pair, 8 cls)
- Per domain layout:
  ```
  <domain>/
    HSI/<class_name>/*.mat       # cube key, shape (256,256,24) float64, calibrated ~[-0.3, 0.94]
    RGB/<class_name>/*.png       # 256x256 RGB
    pairs.csv                    # cols: pair_id, hsi_group, rgb_group, hsi_file, hsi_idx, ..., rgb_file, rgb_idx, ...
    _calibration/                # ignore
  ```
- Class label = `hsi_group` column (= class folder name).
- HSI / RGB filename pattern: `<hsi_file>_<hsi_idx>.mat` / `<rgb_file>_<rgb_idx>.png`.

## Architecture (paper-adapted)

- **HSI stream (local, shallow)**: 3 × (Conv3x3+BN+ReLU+SE) → MaxPool4 → GAP → 64-d.
- **RGB stream (global, deep)**: 4 × (MPSEConv stride-2) interleaved with 3 × (SE-Res ×2) → GAP → 256-d.
- **Fusion**: concat → FC(320→128) + L2(λ=0.02 on this W only) + sigmoid → FC(128→K) → softmax.
- **Loss**: CE + λ·‖W_fusion‖²_F.
- SE reduction r=4.

## Env

- Conda env: `GMoE` (torch 2.8 + CUDA 12.6, torchvision 0.23).
- Run: `conda activate GMoE && python train.py ...`

## Files

```
model.py     # SE / SEConv / MPSEConv / SERes / HSIStream / RGBStream / TwoStream
dataset.py   # build_class_map / compute_hsi_stats / PairsDataset
train.py     # split / loop / early stop / eval (single + multi domain via --domains)
runs/<exp>/  # class_map.json, stats.npz, best.pt, log.csv
```

## Conventions

Follow these 4 rules strictly:

1. **Think Before Coding** — state assumptions, ask if unsure, list options before picking.
2. **Simplicity First** — minimum code, no overdesign. If 200 lines could be 50, rewrite.
3. **Surgical Changes** — only touch what is needed, no opportunistic refactor, match existing style.
4. **Goal-Driven Execution** — define success criteria, verify in a loop, break tasks into a stepped plan.

Each source file target ≤ 150 lines.

## Success criteria (POC)

- smoke: 1 batch forward, no NaN, correct shapes.
- overfit 16 samples → train_acc ≥ 95%.
- POC (M6, K=6) val_acc > 0.5.
- ablation: fused > max(rgb_only, hsi_only) ≥ +2%.

## Multi-domain extension

- `--domains MaiLiao_5 MaiLiao_6 MaiLiao_7` triggers auto class-filter: keep only classes shared by `>= 2` of the selected domains. Single domain = no filter.
- Class matching = exact string equality of folder name. Aliases (e.g. `Leaf Spots` vs `Leaf Spots(Alternaria)`) treated as different classes until user confirms otherwise.
- Current filtered K: M5+M6+M7 → 4 (Anthracnose, Health, Margin Wilted, White Sucking Marks). 2-domain combos → K=2.
