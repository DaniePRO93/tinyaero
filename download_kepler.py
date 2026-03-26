"""
download_kepler.py
------------------
Pulls the Kepler Cumulative KOI table directly from the NASA Exoplanet Archive API.
No account or API key needed — it's public.

What this downloads
-------------------
The Kepler Objects of Interest (KOI) cumulative table: ~9,500 stars, each flagged as:
  - CONFIRMED    → real exoplanet     → label 1
  - CANDIDATE    → possibly real      → label 1 (kept, model learns uncertainty)
  - FALSE POSITIVE → not a planet    → label 0

Key columns we care about (transit features = what the telescope measured):
  koi_period      — orbital period (days)
  koi_time0bk     — time of first transit
  koi_impact      — impact parameter (0 = dead center transit)
  koi_duration    — transit duration (hours)
  koi_depth       — how much light was blocked (ppm)
  koi_prad        — planet radius (Earth radii)
  koi_teq         — equilibrium temperature (K)
  koi_insol       — insolation flux (Earth units)
  koi_model_snr   — signal-to-noise ratio of transit detection
  koi_steff       — star temperature (K)
  koi_slogg       — star surface gravity
  koi_srad        — star radius (Solar radii)
  koi_disposition — CONFIRMED / CANDIDATE / FALSE POSITIVE (our label)

Usage
-----
  python data/download_kepler.py

Output
------
  data/kepler_koi_raw.csv   — raw download, all columns
  data/kepler_koi_clean.csv — filtered to just the columns we need + binary label
"""

import requests
import pandas as pd
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────

DATA_DIR = Path(__file__).parent
RAW_PATH  = DATA_DIR / "kepler_koi_raw.csv"
CLEAN_PATH = DATA_DIR / "kepler_koi_clean.csv"

# NASA Exoplanet Archive TAP endpoint — no key required
TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

# Columns we actually need for the classifier
# (requesting only these = faster download than getAllColumns)
FEATURE_COLS = [
    "kepid",
    "kepoi_name",
    "koi_disposition",   # label source
    "koi_period",        # orbital period (days)
    "koi_time0bk",       # epoch of first transit
    "koi_impact",        # impact parameter
    "koi_duration",      # transit duration (hours)
    "koi_depth",         # transit depth (ppm — parts per million)
    "koi_prad",          # planet radius (Earth radii)
    "koi_teq",           # equilibrium temp (K)
    "koi_insol",         # insolation flux
    "koi_model_snr",     # signal-to-noise ratio
    "koi_steff",         # stellar effective temp (K)
    "koi_slogg",         # stellar surface gravity (log g)
    "koi_srad",          # stellar radius (Solar radii)
    "koi_score",         # disposition score 0-1
]


# ── Download ──────────────────────────────────────────────────────────────────

def download_koi_table() -> pd.DataFrame:
    """Fetch the cumulative KOI table from NASA TAP API."""
    col_list = ", ".join(FEATURE_COLS)
    query = f"SELECT {col_list} FROM cumulative"

    params = {
        "query": query,
        "format": "csv",
    }

    print("Fetching Kepler KOI cumulative table from NASA Exoplanet Archive...")
    print(f"  URL: {TAP_URL}")
    print(f"  Columns: {len(FEATURE_COLS)}")

    response = requests.get(TAP_URL, params=params, timeout=120)
    response.raise_for_status()

    # The API returns CSV — parse it directly from the response text
    from io import StringIO
    df = pd.read_csv(StringIO(response.text))

    print(f"  Downloaded {len(df):,} rows")
    return df


# ── Clean ─────────────────────────────────────────────────────────────────────

def clean_and_label(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert raw KOI table into a clean binary classification dataset.

    Label mapping:
      CONFIRMED     → 1  (it's a planet)
      CANDIDATE     → 1  (likely a planet — model learns this is noisier)
      FALSE POSITIVE → 0 (not a planet)

    Why keep CANDIDATE as label 1?
    The transformer will see a koi_score column (0-1 confidence) that encodes
    the uncertainty. Keeping CANDIDATE in lets the model learn soft signal.
    """

    # Drop rows with no disposition (shouldn't happen, but be safe)
    df = df.dropna(subset=["koi_disposition"])

    # Binary label
    label_map = {
        "CONFIRMED":     1,
        "CANDIDATE":     1,
        "FALSE POSITIVE": 0,
    }
    df["label"] = df["koi_disposition"].map(label_map)
    df = df.dropna(subset=["label"])   # drop any unknown dispositions
    df["label"] = df["label"].astype(int)

    # Drop rows missing all feature values (completely empty)
    feature_only = [c for c in FEATURE_COLS if c not in ("kepid", "kepoi_name", "koi_disposition")]
    df = df.dropna(subset=feature_only, how="all")

    print(f"\nClean dataset:")
    print(f"  Total rows: {len(df):,}")
    print(f"  Planet (label=1): {(df['label'] == 1).sum():,}")
    print(f"  Not planet (label=0): {(df['label'] == 0).sum():,}")
    balance = (df['label'] == 1).mean() * 100
    print(f"  Class balance: {balance:.1f}% positive")
    print(f"\n  Note: class imbalance is expected — we'll handle it in preprocess.py")

    return df


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    DATA_DIR.mkdir(exist_ok=True)

    # Download
    df_raw = download_koi_table()
    df_raw.to_csv(RAW_PATH, index=False)
    print(f"\n  Saved raw → {RAW_PATH}")

    # Clean
    df_clean = clean_and_label(df_raw)
    df_clean.to_csv(CLEAN_PATH, index=False)
    print(f"  Saved clean → {CLEAN_PATH}")

    print("\nDone. Next step: python data/preprocess.py")


if __name__ == "__main__":
    main()
