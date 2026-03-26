# TinyAero

A small transformer neural network trained from scratch on real NASA Kepler exoplanet telescope data.  
Running 100% offline on an Apple M2 MacBook Air. No API cost. No fine-tuning. Built from the ground up.

---

## What this is

Binary classification: given a star's transit features measured by the Kepler space telescope,  
predict whether it has an exoplanet orbiting it.

- **Dataset**: NASA Kepler Objects of Interest (KOI) Cumulative Table — ~9,500 stars
- **Label**: `1` = planet (CONFIRMED or CANDIDATE), `0` = false positive
- **Architecture**: small transformer encoder built from scratch in Apple MLX
- **Hardware**: MacBook Air M2 16GB — unified memory, no discrete GPU needed

---

## Why this matters

Kepler data was used in real published exoplanet research. Training a neural network  
on it — from scratch, without a university — demonstrates genuine AI research capability,  
not just prompt engineering.

---

## Project phases

| Phase | Status | Description |
|-------|--------|-------------|
| 1 — Foundations | ✅ | Python + MLX setup, transformer theory |
| 2 — Real Data | 🔄 | Kepler download, preprocessing pipeline |
| 3 — Train It | ⏳ | Transformer architecture, training loop |
| 4 — Document It | ⏳ | Research write-up, journal |

---

## Setup

```bash
# 1. Clone
git clone https://github.com/yourusername/tinyaero
cd tinyaero

# 2. Install dependencies (requires Python 3.11+, Apple M2 for MLX)
pip install -r requirements.txt

# 3. Download NASA Kepler data
python data/download_kepler.py

# 4. Preprocess (normalize, split train/val/test)
python data/preprocess.py
```

---

## Repo structure

```
tinyaero/
├── data/
│   ├── download_kepler.py   # pulls KOI table from NASA Exoplanet Archive
│   ├── preprocess.py        # normalization, NaN fill, train/val/test split
│   ├── kepler_koi_raw.csv   # raw download (gitignored)
│   ├── kepler_koi_clean.csv # cleaned with binary label
│   ├── train.npz            # training split
│   ├── val.npz              # validation split
│   └── test.npz             # held-out test split
├── model/
│   ├── transformer.py       # architecture from scratch
│   └── train.py             # training loop + W&B logging
├── evaluate.py              # accuracy, confusion matrix, ROC curve
├── requirements.txt
└── README.md
```

---

## Data

Source: [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/) — public domain, no login required.

Features used (13 transit + stellar parameters):

| Feature | Description |
|---------|-------------|
| `koi_period` | Orbital period (days) |
| `koi_duration` | Transit duration (hours) |
| `koi_depth` | Transit depth (ppm) |
| `koi_impact` | Impact parameter |
| `koi_prad` | Planet radius (Earth radii) |
| `koi_model_snr` | Signal-to-noise ratio |
| `koi_score` | Disposition score (0-1) |
| `koi_steff` | Stellar effective temperature (K) |
| `koi_slogg` | Stellar surface gravity |
| `koi_srad` | Stellar radius (Solar radii) |
| `koi_teq` | Equilibrium temperature (K) |
| `koi_insol` | Insolation flux |
| `koi_time0bk` | Epoch of first transit |

---

## Research journal

Started: March 2026  
Entry 1: *"Project TinyAero — train a neural network from scratch to detect exoplanets using NASA Kepler telescope data. Hardware: MacBook Air M2 16GB. Goal: understand neural networks at fundamental level and build toward aerospace AI research."*

---

*Built by Daniel — Guatemala City, Guatemala*
