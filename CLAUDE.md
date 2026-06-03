# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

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

## Architecture (coupled multi-head; Li 2020 streams + Hang 2020 coupling/fusion)

- **HSI stream (local, shallow)**: 3 × (Conv3x3+BN+ReLU+SE) → MaxPool4 → GAP → 64-d. Also exposes `b2` tap (64ch, 256×256).
- **RGB stream (global, deep)**: SEConv stride-2 ×4 interleaved with SE-Res ×2 → GAP → 256-d. Also exposes `d2` tap (64ch, 64×64).
- **Coupled fusion stream**: HSI tap → MaxPool4 (→64×64); both taps → **shared** `SEConv(64→128)` (one weight, run on each tap) → GAP → 128-d each → fuse (`--fusion concat|sum|max`; concat→256, sum/max→128).
- **3 heads**: `head_hsi` (64→128→sigmoid→K, 2-layer), `head_rgb` (256→128→sigmoid→K, 2-layer), `head_fusion` (single Linear→K). Forward returns `(logit_hsi, logit_rgb, logit_fusion)`.
- **Loss** (deep supervision): `L = CE_fusion + λ_aux·(CE_hsi + CE_rgb)`, `λ_aux=0.01`.
- **Decision fusion** (eval-only): weighted sum of 3 softmaxes; weight `u_ji=(a_ji+1e-5)/(Σ_j a_ji+1e-5)`, `a_ji` = per-class **training** accuracy of head j (Hang 2020 eq.8).
- One run trains jointly and reports **4 accuracies**: hsi / rgb / fusion / decision.
- SE reduction r=4. Note: shared coupling `SEConv` shares its BN/SE across both modalities (known caveat; future ablation = conv-only share).

## Env

- Conda env: `GMoE` (torch 2.8 + CUDA 12.6, torchvision 0.23).
- Run: `conda activate GMoE && python train.py ...`
- W&B logging on by default (project `two-stream-rgb-hsi`); pass `--no_wandb` to disable. Falls back to no-op if `wandb` not installed.

## Commands

```bash
# POC single domain (default M6, K=6, single 70/10/20 split) -> 4 accs (hsi/rgb/fusion/decision)
python train.py --domains MaiLiao_6 --exp poc_m6

# pick feature-fusion op (default concat)
python train.py --domains MaiLiao_6 --fusion max --exp m6_max

# Stratified K-fold CV (folds>1; writes runs/<exp>/cv_summary.csv + fold<i>/)
python train.py --domains MaiLiao_6 --folds 5 --exp m6_cv

# multi-domain (auto class-filter to classes shared by >=2 domains)
python train.py --domains MaiLiao_5 MaiLiao_6 MaiLiao_7 --exp all

# convenience sweeps (one run each; forward extra args via "$@")
bash run_m6.sh                  # M6, single split
bash run_all_cv.sh              # M5+M6+M7, 5-fold CV
bash run_m6.sh --no_wandb       # extra flags pass through

# data prep (run once): output_dual/ -> output_dual_256/ (strip pad, resize to 256)
python strip_pad_resize.py
```

No automated test harness. Smoke / 16-sample overfit checks (see Success criteria) are run manually via `train.py`.

## Files

```
model.py             # SE / SEConv / SERes / HSIStream / RGBStream (both expose tap) / TwoStream (coupled, 3 heads)
dataset.py           # list_pairs / filter_shared / build_class_map / compute_hsi_stats / PairsDataset
train.py             # split OR StratifiedKFold (--folds); deep-supervision loss / decision_weights / eval_all (4 accs) / wandb
strip_pad_resize.py  # data prep: output_dual/ -> output_dual_256/
run_m{5,6,7}.sh      # per-domain single run
run_all_cv.sh        # all-domain 5-fold CV
runs/<exp>/          # class_map.json, stats.npz, best.pt, log.csv, test.txt (4 accs + fusion/decision report); CV adds fold<i>/ + cv_summary.csv
```

## Conventions

Follow these 4 rules strictly:

1. **Think Before Coding** — state assumptions, ask if unsure, list options before picking.
2. **Simplicity First** — minimum code, no overdesign. If 200 lines could be 50, rewrite.
3. **Surgical Changes** — only touch what is needed, no opportunistic refactor, match existing style.
4. **Goal-Driven Execution** — define success criteria, verify in a loop, break tasks into a stepped plan.

Each source file target ≤ 150 lines.

## Success criteria (POC)

- smoke: 1 batch forward → 3 logits, no NaN, correct shapes.
- overfit 16 samples → fusion train_acc ≥ 95%.
- POC (M6, K=6) fusion val_acc > 0.5.
- trend (converged run): `fusion ≥ max(hsi, rgb)`, `decision ≥ fusion`.

## Multi-domain extension

- `--domains MaiLiao_5 MaiLiao_6 MaiLiao_7` triggers auto class-filter: keep only classes shared by `>= 2` of the selected domains. Single domain = no filter.
- Class matching = exact string equality of folder name. Aliases (e.g. `Leaf Spots` vs `Leaf Spots(Alternaria)`) treated as different classes until user confirms otherwise.
- Current filtered K: M5+M6+M7 → 4 (Anthracnose, Health, Margin Wilted, White Sucking Marks). 2-domain combos → K=2.
