
import numpy as np
import pandas as pd
import joblib

from tmm import tmm_multilayer_reflectance

# Load trained two-layer kNN model
model = joblib.load("results/models/two layer_knn.pkl")

# Load solar spectrum and optical data
solar = pd.read_csv("data/processed/am1p5g_global_tilt.csv")
silicon = pd.read_csv("data/processed/silicon_green_2008.csv")

materials = {
    "MgF2": "data/processed/mgf2_dodge_o.csv",
    "SiO2": "data/processed/silica_malitson.csv",
    "Si3N4": "data/processed/silicon_nitride_luke.csv"
}

# Wavelength grid
wavelengths = np.arange(310, 1451, 5)

solar = solar[solar["wavelength_nm"].between(310, 1450)]

irradiance = np.interp(
    wavelengths,
    solar["wavelength_nm"],
    solar["irradiance_W_m2_nm"]
)

# Silicon complex refractive index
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

# Generate candidate configurations
candidates = []

for outer_material in materials:
    for inner_material in materials:
        if outer_material == inner_material:
            continue

        for outer_thickness in np.arange(20, 180.1, 1):
            for inner_thickness in np.arange(20, 180.1, 1):
                candidates.append({
                    "outer_material": outer_material,
                    "outer_thickness_nm": outer_thickness,
                    "inner_material": inner_material,
                    "inner_thickness_nm": inner_thickness
                })

candidates = pd.DataFrame(candidates)

print("Total candidate configurations:", len(candidates))

# Predict using kNN
features = [
    "outer_material",
    "outer_thickness_nm",
    "inner_material",
    "inner_thickness_nm"
]

candidates["predicted_reflectance_percent"] = model.predict(
    candidates[features]
)

# Select best predicted configuration
best = candidates.loc[
    candidates["predicted_reflectance_percent"].idxmin()
]

outer_material = best["outer_material"]
inner_material = best["inner_material"]
outer_thickness = best["outer_thickness_nm"]
inner_thickness = best["inner_thickness_nm"]

# Load coating refractive indices
outer_data = pd.read_csv(materials[outer_material])
inner_data = pd.read_csv(materials[inner_material])

outer_n = np.interp(
    wavelengths,
    outer_data["wavelength_nm"],
    outer_data["n"]
)

inner_n = np.interp(
    wavelengths,
    inner_data["wavelength_nm"],
    inner_data["n"]
)

# Exact TMM validation, wavelength by wavelength
reflectance = np.array([
    tmm_multilayer_reflectance(
        wavelength,
        1.0,
        [
            (complex(n_outer), outer_thickness),
            (complex(n_inner), inner_thickness)
        ],
        complex(n_si)
    )
    for wavelength, n_outer, n_inner, n_si in zip(
        wavelengths,
        outer_n,
        inner_n,
        silicon_complex
    )
])

# Irradiance-weighted reflectance
exact_reflectance = (
    np.trapezoid(reflectance * irradiance, wavelengths)
    / np.trapezoid(irradiance, wavelengths)
) * 100

print("\nTWO-LAYER kNN OPTIMISATION")
print("=" * 45)
print("Outer material:", outer_material)
print("Outer thickness:", outer_thickness, "nm")
print("Inner material:", inner_material)
print("Inner thickness:", inner_thickness, "nm")
print(
    "kNN predicted reflectance:",
    round(best["predicted_reflectance_percent"], 6), "%"
)
print("Exact TMM reflectance:", round(exact_reflectance, 6), "%")
print(
    "Prediction error:",
    round(abs(best["predicted_reflectance_percent"] - exact_reflectance), 6),
    "percentage points"
)
