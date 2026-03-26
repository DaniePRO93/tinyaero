"""
preprocess.py
-------------
Takes the clean KOI table and turns it into a ML-ready dataset.

What this does
--------------
1. Selects only the numeric feature columns (no strings, no IDs)
2. Fills missing values — most KOI rows have some NaN columns
3. Normalizes every feature to zero mean, unit variance (standard scaling)
4. Splits into train (80%) / val (10%) / test (10%) with stratification
   so each split has the same planet/non-planet ratio
5. Saves .npz files — NumPy compressed arrays, fast to load in MLX

Why standard scaling?
---------------------
Transformers use dot-product attention. If koi_depth is in the thousands (ppm)
and koi_impact is 0-1, the depth completely dominates the dot products before
the model has learned anything. Scaling every feature to ~N(0,1) levels the field.

Missing values strategy
-----------------------
Most rows are missing 1-3 features. Options:
  a) Drop rows with any NaN → lose ~40% of data. Bad.
  b) Fill with column median → neutral, doesn't invent signal. We use this.
  c) Learn an imputer → overkill for now, revisit in Phase 3.

Usage
-----
  python data/preprocess.py

Output
------
  data/train.npz   — X_train (N, features), y_train (N,)
  data/val.npz     — X_val,   y_val
  data/test.npz    — X_test,  y_test
  data/scaler.pkl  — fitted StandardScaler (needed at inference time)
  data/feature_names.txt — which features, in which order
"""

import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ── Config ────────────────────────────────────────────────────────────────────

DATA_DIR   = Path(__file__).parent
CLEAN_PATH = DATA_DIR / "kepler_koi_clean.csv"

# Numeric feature columns in the order the model will see them
# (matches what download_kepler.py saves — no strings, no IDs, no label)
NUMERIC_FEATURES = [
    "koi_period",       # orbital period
    "koi_time0bk",      # epoch of first transit
    "koi_impact",       # impact parameter
    "koi_duration",     # transit duration
    "koi_depth",        # transit depth (ppm)
    "koi_prad",         # planet radius (Earth radii)
    "koi_teq",          # equilibrium temp (K)
    "koi_insol",        # insolation flux
    "koi_model_snr",    # signal-to-noise ratio
    "koi_steff",        # stellar effective temp
    "koi_slogg",        # stellar surface gravity
    "koi_srad",         # stellar radius
    "koi_score",        # disposition score
]

TRAIN_RATIO = 0.80
VAL_RATIO   = 0.10
TEST_RATIO  = 0.10
RANDOM_SEED = 42


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_clean(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Loaded {len(df):,} rows from {path.name}")
    return df


def select_and_fill(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    Pull numeric features + label.
    Fill NaN with column median (computed on entire dataset — safe because
    we're not leaking label info, and median is label-agnostic).
    """
    # Keep only the features that actually exist in the CSV
    available = [c for c in NUMERIC_FEATURES if c in df.columns]
    missing_cols = set(NUMERIC_FEATURES) - set(available)
    if missing_cols:
        print(f"  Warning: columns not in CSV (will skip): {missing_cols}")

    X_df = df[available].copy()
    y    = df["label"].values.astype(np.int32)

    # NaN counts before fill
    nan_counts = X_df.isna().sum()
    total_nan = nan_counts.sum()
    print(f"\n  Missing values per column (before fill):")
    for col, n in nan_counts[nan_counts > 0].items():
        print(f"    {col}: {n:,} ({n/len(X_df)*100:.1f}%)")
    print(f"  Total NaN cells: {total_nan:,}")

    # Fill with column median
    X_df = X_df.fillna(X_df.median())
    print(f"  Filled with column medians → 0 NaN remaining")

    return X_df.values.astype(np.float32), y, available


def scale(X_train, X_val, X_test):
    """Fit scaler on train only, apply to all splits."""
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)
    return X_train, X_val, X_test, scaler


def split(X, y):
    """Stratified 80/10/10 split."""
    # First cut: 80% train, 20% temp
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=1 - TRAIN_RATIO,
        stratify=y,
        random_state=RANDOM_SEED,
    )
    # Second cut: split temp 50/50 → val and test (each 10% of original)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.5,
        stratify=y_temp,
        random_state=RANDOM_SEED,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def print_split_stats(y_train, y_val, y_test):
    for name, y in [("Train", y_train), ("Val", y_val), ("Test", y_test)]:
        pos = y.sum()
        pct = pos / len(y) * 100
        print(f"  {name}: {len(y):,} rows | {pos:,} planets ({pct:.1f}%)")


def save(X, y, path: Path):
    np.savez_compressed(path, X=X, y=y)
    print(f"  Saved → {path} ({X.shape[0]:,} rows, {X.shape[1]} features)")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 55)
    print("TinyAero — preprocessing")
    print("=" * 55)

    # 1. Load
    df = load_clean(CLEAN_PATH)

    # 2. Extract features + fill NaN
    X, y, feature_names = select_and_fill(df)
    print(f"\n  Feature matrix shape: {X.shape}")
    print(f"  Features used ({len(feature_names)}): {feature_names}")

    # 3. Split
    print("\nSplitting...")
    X_train, X_val, X_test, y_train, y_val, y_test = split(X, y)
    print_split_stats(y_train, y_val, y_test)

    # 4. Scale (fit on train only — critical, do not leak val/test stats)
    print("\nScaling (StandardScaler fit on train split only)...")
    X_train, X_val, X_test, scaler = scale(X_train, X_val, X_test)
    print(f"  Train mean after scaling (should be ~0): {X_train.mean():.4f}")
    print(f"  Train std after scaling (should be ~1):  {X_train.std():.4f}")

    # 5. Save
    print("\nSaving...")
    save(X_train, y_train, DATA_DIR / "train.npz")
    save(X_val,   y_val,   DATA_DIR / "val.npz")
    save(X_test,  y_test,  DATA_DIR / "test.npz")

    # Save scaler — you'll need this at inference time
    with open(DATA_DIR / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    print(f"  Saved → {DATA_DIR / 'scaler.pkl'}")

    # Save feature names so the model knows what it's eating
    with open(DATA_DIR / "feature_names.txt", "w") as f:
        f.write("\n".join(feature_names))
    print(f"  Saved → {DATA_DIR / 'feature_names.txt'}")

    print("\nDone. Next step: python model/transformer.py")
    print(f"\nQuick sanity check — load train split:")
    print(f"  data = np.load('data/train.npz')")
    print(f"  X, y = data['X'], data['y']")
    print(f"  print(X.shape, y.shape)  # should be ({X_train.shape[0]}, {X_train.shape[1]}) ({y_train.shape[0]},)")


if __name__ == "__main__":
    main()
