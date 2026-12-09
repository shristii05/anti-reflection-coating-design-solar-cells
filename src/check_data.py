"""Basic sanity checks for prepared material CSV files."""
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"

for path in sorted(DATA.glob("*.csv")):
    try:
        df = pd.read_csv(path)
        print(f"\n{path.name}: {len(df)} rows")
        print("Columns:", list(df.columns))
        if {"wavelength_nm", "n", "k"}.issubset(df.columns):
            print(f"Range: {df.wavelength_nm.min():.1f}–{df.wavelength_nm.max():.1f} nm")
            print(f"n range: {df.n.min():.4g}–{df.n.max():.4g}")
            print(f"k range: {df.k.min():.4g}–{df.k.max():.4g}")
    except Exception as exc:
        print(f"{path.name}: unable to inspect ({exc})")
