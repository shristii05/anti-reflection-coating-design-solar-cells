
import numpy as np
import pandas as pd
import joblib

from tmm import fresnel_reflectance, tmm_reflectance

# Load trained kNN model
model = joblib.load("results/models/single layer_knn.pkl")

# Load optical data
solar = pd.read_csv("data/processed/am1p5g_global_tilt.csv")
silicon = pd.read_csv("data/processed/silicon_green_2008.csv")

materials = {
    "MgF2": "data/processed/mgf2_dodge_o.csv",
    "SiO2": "data/processed/silica_malitson.csv",
    "Si3N4": "data/processed/silicon_nitride_luke.csv"
}

# Simulation wavelength grid
wavelengths = np.arange(310, 1451, 5)

solar = solar[
    solar["wavelength_nm"].between(310, 1450)
]

irradiance = np.interp(
    wavelengths,
    solar["wavelength_nm"],
    solar["irradiance_W_m2_nm"]
)

si_n = np.interp(
    wavelengths,
    silicon["wavelength_nm"],
    silicon["n"]
)

si_k = np.interp(
    wavelengths,
    silicon["wavelength_nm"],
    silicon["k"]
)

silicon_complex = si_n + 1j * si_k

# Generate candidate designs
candidates = []

for material in materials:
    for thickness in np.arange(20, 200.1, 0.5):
        candidates.append({
            "material": material,
            "thickness_nm": thickness
        })

candidates = pd.DataFrame(candidates)

# Predict reflectance using kNN
candidates["predicted_reflectance_percent"] = model.predict(
    candidates[["material", "thickness_nm"]]
)

# Select the best predicted design
best = candidates.loc[
    candidates["predicted_reflectance_percent"].idxmin()
]

material = best["material"]
thickness = best["thickness_nm"]

# Load selected coating's refractive index
coating = pd.read_csv(materials[material])

coating_n = np.interp(
    wavelengths,
    coating["wavelength_nm"],
    coating["n"]
)

# Validate using exact TMM
reflectance = np.array([
    tmm_reflectance(
        wavelength,
        1.0,
        n_layer,
        thickness,
        n_si
    )
    for wavelength, n_layer, n_si in zip(
        wavelengths,
        coating_n,
        silicon_complex
    )
])

weighted_reflectance = (
    np.trapezoid(reflectance * irradiance, wavelengths)
    / np.trapezoid(irradiance, wavelengths)
) * 100

print("\nSINGLE-LAYER kNN OPTIMISATION")
print("=" * 45)
print("Selected material:", material)
print("Selected thickness:", thickness, "nm")
print("kNN predicted reflectance:",
      round(best["predicted_reflectance_percent"], 6), "%")
print("Exact TMM reflectance:",
      round(weighted_reflectance, 6), "%")
print("Prediction error:",
      round(abs(best["predicted_reflectance_percent"] -
                weighted_reflectance), 6),
      "percentage points")

