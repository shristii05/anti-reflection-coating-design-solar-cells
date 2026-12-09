
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

from tmm import tmm_multilayer_reflectance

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

# Calculate exact two-layer TMM reflectance
def calculate_reflectance(outer_n, inner_n, outer_d, inner_d):

    reflectance = np.array([
        tmm_multilayer_reflectance(
            wavelength,
            1.0,
            [
                (complex(n_outer), outer_d),
                (complex(n_inner), inner_d)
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

    weighted = (
        np.trapezoid(reflectance * irradiance, wavelengths)
        / np.trapezoid(irradiance, wavelengths)
    ) * 100

    return weighted


results = []

# Test all six ordered combinations of different materials
for outer_material in materials:

    for inner_material in materials:

        if outer_material == inner_material:
            continue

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

        # Objective function
        def objective(x):
            outer_d, inner_d = x

            return calculate_reflectance(
                outer_n,
                inner_n,
                outer_d,
                inner_d
            )

        # Differential Evolution
        result = differential_evolution(
            objective,
            bounds=[(20, 180), (20, 180)],
            maxiter=60,
            popsize=10,
            seed=42,
            tol=1e-7,
            polish=False
        )

        results.append({
            "outer_material": outer_material,
            "outer_thickness_nm": result.x[0],
            "inner_material": inner_material,
            "inner_thickness_nm": result.x[1],
            "weighted_reflectance_percent": result.fun,
            "function_evaluations": result.nfev,
            "success": result.success
        })

        print(f"\n{outer_material} / {inner_material}")
        print("Outer thickness:", round(result.x[0], 4), "nm")
        print("Inner thickness:", round(result.x[1], 4), "nm")
        print("Weighted reflectance:", round(result.fun, 6), "%")
        print("Function evaluations:", result.nfev)

# Save results
results_df = pd.DataFrame(results)

results_df.to_csv(
    "results/two_layer_direct_de_results.csv",
    index=False
)

print("\nFINAL TWO-LAYER DIRECT DE RESULTS")
print("=" * 55)

print(
    results_df.sort_values(
        "weighted_reflectance_percent"
    ).to_string(index=False)
)

print("\nResults saved to results/two_layer_direct_de_results.csv")
