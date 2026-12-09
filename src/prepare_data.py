"""Prepare the official ASTM G173 spectrum and selected optical-constant records."""
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

def prepare_solar_spectrum():
    source = RAW / "astmg173.xls"
    if not source.exists():
        print("Missing data/raw/astmg173.xls. Run python src\\download_data.py first.")
        return False

    # ASTM G173 workbook columns are wavelength, extraterrestrial, global 37-degree tilt,
    # and direct normal spectral irradiance. The third column is the AM1.5G target.
    df = pd.read_excel(source, header=0)
    if df.shape[1] < 4:
        # Some workbook versions may not expose a header row.
        df = pd.read_excel(source, header=None)

    print("\nASTM G173 workbook columns:")
    for i, col in enumerate(df.columns):
        print(f"  {i}: {col}")

    # Use positional columns from the official table definition:
    # 0 wavelength (nm), 2 global total irradiance on 37-degree tilted plane.
    wavelength = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    global_tilt = pd.to_numeric(df.iloc[:, 2], errors="coerce")
    solar = pd.DataFrame({
        "wavelength_nm": wavelength,
        "irradiance_W_m2_nm": global_tilt,
    }).dropna()
    solar = solar[(solar["wavelength_nm"] > 0) & (solar["irradiance_W_m2_nm"] >= 0)]
    solar = solar.sort_values("wavelength_nm").drop_duplicates("wavelength_nm")

    if len(solar) < 100:
        raise RuntimeError(
            "Too few rows were parsed from ASTM G173. Do not proceed; send me the printed column names."
        )

    solar.to_csv(OUT / "am1p5g_global_tilt.csv", index=False)
    print(f"\nPrepared am1p5g_global_tilt.csv: {len(solar)} rows")
    print(f"Wavelength range: {solar.wavelength_nm.min():.1f}–{solar.wavelength_nm.max():.1f} nm")
    print(f"Integrated irradiance (all supplied wavelengths): "
          f"{np.trapezoid(solar.irradiance_W_m2_nm, solar.wavelength_nm):.2f} W/m^2")
    return True

def parse_rii_yaml(path: Path, output_name: str):
    record = yaml.safe_load(path.read_text(encoding="utf-8"))
    blocks = record.get("DATA", [])
    if isinstance(blocks, dict):
        blocks = [blocks]

    for block in blocks:
        kind = str(block.get("type", "")).lower()

        if kind == "tabulated nk":
            arr = np.loadtxt(block["data"].strip().splitlines())
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            if arr.shape[1] < 3:
                print(f"Unsupported nk table in {path.name}: expected wavelength,n,k.")
                continue
            # Refractiveindex.info tabulated wavelengths are in micrometres.
            df = pd.DataFrame({
                "wavelength_nm": arr[:, 0] * 1000.0,
                "n": arr[:, 1],
                "k": arr[:, 2],
            })
            df.to_csv(OUT / output_name, index=False)
            print(f"Prepared {output_name}: {len(df)} n,k rows")
            return True

        if kind == "tabulated n":
            arr = np.loadtxt(block["data"].strip().splitlines())
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            df = pd.DataFrame({
                "wavelength_nm": arr[:, 0] * 1000.0,
                "n": arr[:, 1],
                "k": np.zeros(len(arr)),
            })
            df.to_csv(OUT / output_name, index=False)
            print(f"Prepared {output_name}: {len(df)} n-only rows; k=0 assumption")
            return True

        if kind == "formula 1":
            lo, hi = map(float, block["wavelength_range"].split())
            coeff = [float(x) for x in str(block["coefficients"]).split()]
            # Formula 1: n^2 = 1 + sum(B_i * lambda^2 / (lambda^2 - C_i^2)).
            if len(coeff) < 3 or (len(coeff) - 1) % 2:
                print(f"Unsupported formula-1 coefficients in {path.name}")
                continue
            wavelength_um = np.linspace(lo, hi, 2001)
            lam2 = wavelength_um ** 2
            n2 = np.full_like(wavelength_um, 1.0 + coeff[0])
            for j in range(1, len(coeff), 2):
                B, C = coeff[j], coeff[j + 1]
                n2 += B * lam2 / (lam2 - C ** 2)
            n = np.sqrt(n2)
            df = pd.DataFrame({
                "wavelength_nm": wavelength_um * 1000.0,
                "n": n,
                "k": np.zeros_like(n),
            })
            df.to_csv(OUT / output_name, index=False)
            print(f"Prepared {output_name}: {len(df)} Sellmeier-evaluated rows; k=0")
            return True

    print(f"NOT CONVERTED: {path.name}; DATA type not supported by this preparation script.")
    return False

def main():
    prepare_solar_spectrum()
    mapping = [
        ("silicon_green_2008.yml", "silicon_green_2008.csv"),
        ("silica_malitson.yml", "silica_malitson.csv"),
        ("mgf2_dodge_o.yml", "mgf2_dodge_o.csv"),
        ("silicon_nitride_luke.yml", "silicon_nitride_luke.csv"),
    ]
    for source, target in mapping:
        path = RAW / source
        if path.exists():
            parse_rii_yaml(path, target)
        else:
            print(f"Missing source file: {source}")
    print("\nPreparation pass finished. Inspect the output CSVs and send me the terminal output.")

if __name__ == "__main__":
    main()
