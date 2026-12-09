# Anti-Reflection Coating Design for Silicon Solar Cells

**Computational Modelling, Optical Analysis and Optimisation of Single-Layer and Double-Layer Anti-Reflection Coatings**

This project investigates the optical performance of anti-reflection coatings (ARCs) on silicon solar cells using computational modelling, the Transfer Matrix Method (TMM), numerical optimisation and machine learning.

The primary objective is to analyse how coating material selection, refractive index and film thickness influence the reflectance of silicon, and to identify coating configurations that minimise solar-weighted reflectance.

## Project Overview

Reflection losses at the front surface of silicon solar cells reduce the amount of incident sunlight available for absorption. Anti-reflection coatings help minimise these losses by controlling optical interference at material interfaces.

This project implements and compares:

- Single-layer anti-reflection coatings.
- Double-layer anti-reflection coatings.
- Different dielectric coating materials.
- Coating thickness optimisation.
- Machine learning-based reflectance prediction.
- Thickness sensitivity and robustness analysis.

The analysis uses wavelength-dependent optical constants and the AM1.5G reference solar spectrum to evaluate coating performance over the selected wavelength range.

## Objectives

1. Develop a computational model for analysing optical reflectance at silicon and coating interfaces.
2. Implement the Transfer Matrix Method for single-layer and multilayer coating configurations.
3. Evaluate different coating materials based on their optical properties.
4. Optimise coating thickness using Differential Evolution.
5. Generate datasets for single-layer and double-layer coating configurations.
6. Train K-Nearest Neighbors (KNN) and Ridge Regression models for reflectance prediction.
7. Compare coating configurations and examine their sensitivity to thickness variations.

## Methodology

### 1. Optical Modelling Using Transfer Matrix Method

The Transfer Matrix Method (TMM) is implemented to calculate wavelength-dependent reflectance at normal incidence.

The model considers:

- Incident medium (air).
- Anti-reflection coating layer or layers.
- Silicon substrate.

For a single-layer configuration, the optical response is calculated using the refractive indices of the incident medium, coating and silicon substrate.

The multilayer implementation extends the calculation to double-layer coating structures, accounting for interference effects across multiple interfaces.

### 2. Solar-Weighted Reflectance

Reflectance is evaluated across the wavelength range using the AM1.5G reference solar spectrum.

Solar-weighted reflectance is used as the primary optimisation objective. It represents the reflectance averaged with respect to the spectral distribution of incident solar irradiance.

The objective is to minimise solar-weighted reflectance rather than optimise performance at a single wavelength.

### 3. Coating Thickness Optimisation

Differential Evolution (DE), a population-based global optimisation algorithm, is used to identify suitable coating thickness configurations.

The optimisation is implemented separately for:

- Single-layer coating configurations.
- Double-layer coating configurations.

The optimised configurations are evaluated using the TMM-based optical model.

### 4. Machine Learning Models

Machine learning models are developed to predict solar-weighted reflectance from coating configuration and thickness parameters.

The implemented algorithms include:

- K-Nearest Neighbors (KNN) Regression.
- Ridge Regression.

Separate datasets and model training workflows are maintained for single-layer and double-layer configurations.

Model performance is evaluated using:

- R² Score.
- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).

### 5. Robustness Analysis

A thickness sensitivity analysis is performed to examine how variations in coating thickness influence solar-weighted reflectance.

This helps assess the stability of the optimised coating configuration under deviations from its selected thickness values.

## Technologies and Tools

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Numerical Computing | NumPy, SciPy |
| Data Processing | Pandas |
| Optical Modelling | Transfer Matrix Method |
| Optimisation | Differential Evolution |
| Machine Learning | Scikit-learn |
| Data Visualisation | Matplotlib |
| Development Environment | VS Code |

## Project Structure

```text
anti-reflection-coating-design-solar-cells/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── src/
│   ├── tmm.py
│   ├── run_single_layer.py
│   ├── run_two_layer.py
│   ├── generate_dataset.py
│   ├── optimise_single_layer_de.py
│   ├── optimise_two_layer_de.py
│   ├── optimise_single_layer_knn.py
│   ├── optimise_two_layer_knn.py
│   ├── train_knn.py
│   ├── train_ridge.py
│   ├── robustness_analysis.py
│   ├── compare_materials.py
│   ├── refine_materials.py
│   └── ...
│
├── results/
│   ├── models/
│   ├── *.csv
│   └── *.png
│
├── DATA_SOURCES.md
├── requirements.txt
├── setup_windows.bat
└── README.md
```

## Dataset and Material Sources

The project uses publicly available optical data and reference solar irradiance data.

**1. Solar Spectrum**

ASTM G173-03 reference solar spectrum, using the Global 37° Tilt dataset for AM1.5G irradiance.

Source: [National Laboratory of the Rockies – Solar Spectra](https://www.nlr.gov/grid/solar-resource/spectra-am1.5)

**2. Optical Constants**

Optical constants are obtained from the [Refractiveindex.info Database](https://github.com/polyanskiy/refractiveindex.info-database).

The implemented material datasets include:

| Material | Optical Data Reference |
|---|---|
| Silicon (Si) | Green (2008) |
| Silicon Dioxide (SiO₂) | Malitson |
| Magnesium Fluoride (MgF₂) | Dodge – Ordinary Ray |
| Silicon Nitride (Si₃N₄) | Luke |

Additional details and data attribution are provided in `DATA_SOURCES.md`.

## Results and Visualisation

The `results/` directory contains generated numerical results, model evaluation metrics and visualisations.

Some of the generated outputs include:

- Reflectance spectra for bare and coated silicon.
- Single-layer and double-layer optimisation comparisons.
- Material comparison and ranking plots.
- Coating thickness optimisation results.
- KNN and Ridge regression performance comparisons.
- Thickness robustness analysis and heatmaps.

These outputs allow comparison of optical performance across different coating materials and configurations.

## Installation and Setup

**Prerequisites**

- Python 3.11 or later.
- Git.
- Visual Studio Code (recommended).

**Step 1: Clone the repository**

```bash
git clone https://github.com/shristii05/anti-reflection-coating-design-solar-cells.git
cd anti-reflection-coating-design-solar-cells
```

**Step 2: Create a virtual environment**

```bash
python -m venv .venv
```

**Step 3: Activate the environment**

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

**Step 4: Install dependencies**

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Running the Project

Run the following commands from the project root directory.

**Single-layer optical analysis**

```bash
python src/run_single_layer.py
```

**Double-layer optical analysis**

```bash
python src/run_two_layer.py
```

**Generate coating datasets**

```bash
python src/generate_dataset.py
```

**Single-layer Differential Evolution optimisation**

```bash
python src/optimise_single_layer_de.py
```

**Double-layer Differential Evolution optimisation**

```bash
python src/optimise_two_layer_de.py
```

**Train machine learning models**

```bash
python src/train_knn.py
python src/train_ridge.py
```

**Perform robustness analysis**

```bash
python src/robustness_analysis.py
```

Generated outputs are saved in the `results/` directory.

## Scope and Limitations

- The current optical modelling implementation evaluates reflectance at normal incidence.
- Results are based on computational simulations and the optical constants provided by the selected reference datasets.
- Material optical properties depend on the specific material form and fabrication conditions.
- The analysis focuses on optical reflectance and does not directly establish experimentally measured improvements in solar-cell conversion efficiency.
- Machine learning predictions depend on the coverage and quality of the generated datasets.

## References

1. ASTM G173-03 Reference Solar Spectra, National Laboratory of the Rockies.
2. Polyanskiy, M. N. (2024). Refractiveindex.info database of optical constants. *Scientific Data*, 11, 94. https://doi.org/10.1038/s41597-023-02898-2
3. Green, M. A. (2008). Self-consistent optical parameters of intrinsic silicon at 300 K including temperature coefficients. *Solar Energy Materials and Solar Cells*.

---

**Project Repository:** [anti-reflection-coating-design-solar-cells](https://github.com/shristii05/anti-reflection-coating-design-solar-cells)

*An academic computational modelling project focused on the optical design and optimisation of anti-reflection coatings for silicon photovoltaic devices.*