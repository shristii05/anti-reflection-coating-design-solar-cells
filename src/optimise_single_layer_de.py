
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

from tmm import tmm_reflectance

# Load solar spectrum and optical constants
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

# Calculate exact TMM weighted reflectance
def calculate_reflectance(material_n, thickness):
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
            material_n,
            silicon_complex
        )
    ])

    weighted = (
        np.trapezoid(reflectance * irradiance, wavelengths)
        / np.trapezoid(irradiance, wavelengths)
    ) * 100

    return weighted


results = []

# Run Differential Evolution separately for each material
for material, filepath in materials.items():

    coating = pd.read_csv(filepath)

    coating_n = np.interp(
        wavelengths,
        coating["wavelength_nm"],
        coating["n"]
    )

    # Objective function: minimise weighted reflectance
    def objective(x):
        thickness = x[0]
        return calculate_reflectance(coating_n, thickness)

    result = differential_evolution(
        objective,
        bounds=[(20, 200)],
        maxiter=60,
        popsize=10,
        seed=42,
        tol=1e-7,
        polish=False
    )

    results.append({
        "material": material,
        "thickness_nm": result.x[0],
        "weighted_reflectance_percent": result.fun,
        "function_evaluations": result.nfev,
        "success": result.success
    })

    print(f"\nMaterial: {material}")
    print("Optimal thickness:", round(result.x[0], 4), "nm")
    print("Weighted reflectance:", round(result.fun, 6), "%")
    print("Function evaluations:", result.nfev)

# Save results
results_df = pd.DataFrame(results)

results_df.to_csv(
    "results/single_layer_direct_de_results.csv",
    index=False
)

print("\nFINAL SINGLE-LAYER DIRECT DE RESULTS")
print("=" * 45)

print(
    results_df.sort_values(
        "weighted_reflectance_percent"
    ).to_string(index=False)
)

print("\nResults saved to results/single_layer_direct_de_results.csv")
