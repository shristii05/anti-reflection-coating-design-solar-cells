# Anti-Reflection Coating Design for Silicon Solar Cells

Starter repository for the six-week Windows/Python project.

## What this starter does
- Creates a clean Python project structure.
- Downloads the ASTM G173 reference solar spectrum from NLR.
- Downloads the public refractiveindex.info database archive.
- Extracts candidate optical-constant YAML records for silicon and coating materials.
- Converts supported tabulated `n,k` or Sellmeier formula-1 records into CSV files.

**Important:** The raw scientific datasets are downloaded on your Windows computer when you run the scripts. They are not embedded in this starter ZIP. The chat execution environment could not reach the external download hosts.

## Recommended wavelength interval
Use 300–1100 nm as the initial solar-cell analysis interval, but only after checking that every selected material has valid data across the interval. Silicon Green (2008) covers 250–1450 nm. Fused silica Malitson covers 210 nm onward. The selected MgF2 and Si3N4 records must be checked for range and form before use.

## Windows setup

1. Install Python 3.11 from https://www.python.org/downloads/ and tick **Add Python to PATH**.
2. Open this folder in VS Code.
3. Open Terminal > New Terminal.
4. Run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run this once in that terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

5. Download source data:

```powershell
python src\download_data.py
```

6. Prepare CSV files:

```powershell
python src\prepare_data.py
```

7. Check the outputs under `data/processed/`.

## Data sources and attribution

### Solar spectrum
ASTM G173-03 reference spectrum, downloaded from the U.S. National Laboratory of the Rockies (formerly NREL) reference spectra page:
https://www.nlr.gov/grid/solar-resource/spectra-am1.5

Use the **Global 37° Tilt** column as the initial AM1.5G spectrum. The standard describes the reference surface and atmospheric conditions on the source page.

### Optical constants
Refractiveindex.info database:
https://github.com/polyanskiy/refractiveindex.info-database
Database is CC0 public domain. Cite:
Polyanskiy, M. N. (2024). Refractiveindex.info database of optical constants. Scientific Data, 11, 94. https://doi.org/10.1038/s41597-023-02898-2

Candidate records:
- Silicon: Green-2008 (intrinsic crystalline silicon, 300 K).
- Silicon dioxide: Malitson (fused silica, 20 °C).
- Magnesium fluoride: Dodge-o (ordinary ray; MgF2 is birefringent).
- Silicon nitride: Luke (check the record's exact material form and wavelength coverage before including).

Do not assume all records describe the exact same thin-film manufacturing process. The database record and original paper must be documented in the final report.

## Current project conventions
- Wavelengths in processed CSV files are in **nm**.
- Refractive index columns are `n` and `k`.
- Optical constants are interpolated only inside the measured/tabulated wavelength range. Do not extrapolate silently.
- Keep raw source files unchanged in `data/raw/`.
- Keep derived, aligned files in `data/processed/`.

## Phase 1 completion checklist
- [ ] Python 3.11 installed
- [ ] VS Code installed
- [ ] Virtual environment activated
- [ ] Requirements installed

## Phase 2 completion checklist
- [ ] ASTM G173 archive downloaded and identified
- [ ] Global 37° Tilt spectrum extracted to CSV
- [ ] Optical-constants archive downloaded
- [ ] Candidate material records extracted
- [ ] Coverage and source notes checked
- [ ] Processed files saved under `data/processed/`
