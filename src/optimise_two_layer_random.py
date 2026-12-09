
import numpy as np
import pandas as pd

from tmm import tmm_multilayer_reflectance

# Reproducibility
rng = np.random.default_rng(42)

# Load solar spectrum and optical data
solar = pd.read_csv("data/processed/am1p5g_global_tilt.csv")
silicon = pd.read_csv("data/processed/silicon_green_2008.csv")

materials = {
    "MgF2": "data/processed/mgf2_dodge_o.csv",
    "SiO2": "data/processed/silica_malitson.csv",
    "Si3N4": "data/processed/silicon_nitride_luke.csv"
}

# Wavelength grid: 310–1450 nm at 5 nm intervals
wavelengths = np.arange(310, 1451, 5)

solar = solar[solar["wavelength_nm"].between(310, 1450)]

irradiance = np.interp(
    wavelengths,
    solar["wavelength_nm"],
    solar["irradiance_W_m2_nm"]
)

# Silicon optical constants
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

# Random search settings
NUM_SAMPLES = 900
THICKNESS_MIN = 20
THICKNESS_MAX = 180

results = []

# Evaluate every ordered combination
for outer_material in materials:

    for inner_material in materials:

        if outer_material == inner_material:
            continue

        outer_data = pd.read_csv(materials[outer_material])
        inner_data = pd.read_csv(materials[inner_material])

        # Interpolate refractive indices onto common wavelength grid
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

        best_reflectance = float("inf")
        best_outer_d = None
        best_inner_d = None

        # Generate and evaluate random thickness combinations
        for _ in range(NUM_SAMPLES):

            outer_d = rng.uniform(
                THICKNESS_MIN,
                THICKNESS_MAX
            )

            inner_d = rng.uniform(
                THICKNESS_MIN,
                THICKNESS_MAX
            )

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
                for wavelength, n_outer, n_inner, n_si
                in zip(
                    wavelengths,
                    outer_n,
                    inner_n,
                    silicon_complex
                )
            ])

            weighted_reflectance = (
                np.trapezoid(
                    reflectance * irradiance,
                    wavelengths
                )
                / np.trapezoid(irradiance, wavelengths)
            ) * 100

            if weighted_reflectance < best_reflectance:

                best_reflectance = weighted_reflectance
                best_outer_d = outer_d
                best_inner_d = inner_d

        results.append({
            "outer_material": outer_material,
            "outer_thickness_nm": best_outer_d,
            "inner_material": inner_material,
            "inner_thickness_nm": best_inner_d,
            "weighted_reflectance_percent": best_reflectance,
            "function_evaluations": NUM_SAMPLES
        })

        print(f"\n{outer_material} / {inner_material}")
        print("Outer thickness:", round(best_outer_d, 4), "nm")
        print("Inner thickness:", round(best_inner_d, 4), "nm")
        print("Weighted reflectance:", round(best_reflectance, 6), "%")
        print("Function evaluations:", NUM_SAMPLES)

# Save results
results_df = pd.DataFrame(results)

results_df.to_csv(
    "results/two_layer_random_results.csv",
    index=False
)

print("\nFINAL TWO-LAYER RANDOM SEARCH RESULTS")
print("=" * 55)

print(
    results_df.sort_values(
        "weighted_reflectance_percent"
    ).to_string(index=False)
)

print("\nResults saved to results/two_layer_random_results.csv")
