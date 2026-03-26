# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

TinyAero — binary classifier built with a small transformer trained on NASA Kepler exoplanet data (~9,500 stars). Predicts whether a star has an orbiting exoplanet. Built entirely in Apple MLX; runs offline on Apple M2.

## Commands

```bash
# Install dependencies (Python 3.11+, Apple M2 required for MLX)
pip install -r requirements.txt

# 1. Download NASA Kepler KOI table (no API key needed)
python download_kepler.py

# 2. Preprocess: normalize, fill NaN, stratified 80/10/10 split
python preprocess.py

# 3. Smoke test the transformer architecture
python model/transformer.py

# 4. Train (defaults: 30 epochs, lr=3e-4, batch=256)
python model/train.py

# Train with custom hyperparameters
python model/train.py --epochs 50 --lr 3e-4 --batch_size 256 --d_model 64 --n_layers 2
```

Note: `download_kepler.py` and `preprocess.py` are at the repo root (not `data/` as the README diagram shows).

## Architecture

**Data pipeline** (download → preprocess → train):
- `download_kepler.py` — fetches the KOI cumulative table via NASA TAP API, maps `CONFIRMED`/`CANDIDATE` → label 1 and `FALSE POSITIVE` → label 0, saves `kepler_koi_raw.csv` and `kepler_koi_clean.csv`
- `preprocess.py` — selects 13 numeric features, fills NaN with column median, fits a `StandardScaler` on train only (saved to `scaler.pkl`), outputs `train.npz` / `val.npz` / `test.npz`

**Model** (`model/transformer.py` → `TinyAero`):
- Input `(batch, 13)` features are treated as a sequence of 13 tokens
- `FeatureEmbedding`: each scalar feature gets its own weight/bias → `(batch, 13, d_model=64)`
- Learned positional embedding added per feature position
- 2× `TransformerEncoderLayer` (pre-norm, 4-head attention, FFN dim=256)
- Mean-pool over the 13 feature tokens → `Linear(64 → 1)` binary logit
- Total: ~103K parameters

**Training** (`model/train.py`):
- Weighted binary cross-entropy to handle class imbalance (`pos_weight = n_neg / n_pos`)
- Adam optimizer, checkpoints saved to `checkpoints/best.npz` (best val acc) and `checkpoints/last.npz`
- Optional W&B logging (falls back gracefully if unavailable)
- MLX lazy execution pattern: `mx.eval()` is called explicitly after each step

## Key design decisions

- **StandardScaler is required at inference**: the fitted scaler is saved to `scaler.pkl` — any new data must be transformed with it before feeding the model
- **CANDIDATE kept as label 1**: the `koi_score` feature (0–1 confidence) encodes uncertainty, so the model learns soft signal from candidates rather than discarding them
- **Pre-norm vs post-norm**: pre-LayerNorm is used in `TransformerEncoderLayer` for training stability at small scale
- **MLX arrays vs NumPy**: data is loaded as NumPy, converted to `mx.array` per mini-batch; MLX does not support in-place ops — always assign results back
