
import numpy as np
import pandas as pd

from tmm import tmm_multilayer_reflectance

# Best design obtained from direct TMM Differential Evolution
OUTER_MATERIAL = "MgF2"
INNER_MATERIAL = "Si3N4"

OUTER_THICKNESS = 100.985545
INNER_THICKNESS = 65.726829

# Load optical and solar data
solar = pd.read_csv("data/processed/am1p5g_global_tilt.csv")
silicon = pd.read_csv("data/processed/silicon_green_2008.csv")

outer_data = pd.read_csv("data/processed/mgf2_dodge_o.csv")
inner_data = pd.read_csv("data/processed/silicon_nitride_luke.csv")

# Use the same wavelength grid as our optimisation experiments
wavelengths = np.arange(310, 1451, 5)

solar = solar[solar["wavelength_nm"].between(310, 1450)]

irradiance = np.interp(
    wavelengths,
    solar["wavelength_nm"],
    solar["irradiance_W_m2_nm"]
)

# Interpolate refractive indices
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

# Calculate weighted reflectance for a given thickness pair
def calculate_weighted_reflectance(outer_d, inner_d):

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

    return weighted_reflectance


# Baseline reflectance
baseline = calculate_weighted_reflectance(
    OUTER_THICKNESS,
    INNER_THICKNESS
)

print("BASELINE DESIGN")
print("---------------------------")
print(f"MgF2 thickness: {OUTER_THICKNESS:.4f} nm")
print(f"Si3N4 thickness: {INNER_THICKNESS:.4f} nm")
print(f"Weighted reflectance: {baseline:.6f}%")

# Thickness deviations to investigate
deviations = [-5, -2, 0, 2, 5]

results = []

# Evaluate all 25 combinations
for outer_delta in deviations:

    for inner_delta in deviations:

        actual_outer = OUTER_THICKNESS + outer_delta
        actual_inner = INNER_THICKNESS + inner_delta

        reflectance = calculate_weighted_reflectance(
            actual_outer,
            actual_inner
        )

        change = reflectance - baseline

        results.append({
            "outer_deviation_nm": outer_delta,
            "inner_deviation_nm": inner_delta,
            "outer_thickness_nm": actual_outer,
            "inner_thickness_nm": actual_inner,
            "weighted_reflectance_percent": reflectance,
            "change_from_baseline_pp": change
        })

# Create results table
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "weighted_reflectance_percent"
)

results_df.to_csv(
    "results/robustness_analysis.csv",
    index=False
)

print("\nROBUSTNESS ANALYSIS RESULTS")
print("=" * 75)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

# Worst-case result
worst = results_df.loc[
    results_df["weighted_reflectance_percent"].idxmax()
]

print("\nWORST-CASE RESULT")
print("---------------------------")
print(
    f"Outer deviation: {worst['outer_deviation_nm']:+.0f} nm"
)
print(
    f"Inner deviation: {worst['inner_deviation_nm']:+.0f} nm"
)
print(
    f"Weighted reflectance: "
    f"{worst['weighted_reflectance_percent']:.6f}%"
)
print(
    f"Increase from baseline: "
    f"{worst['change_from_baseline_pp']:.6f} percentage points"
)

print("\nResults saved to results/robustness_analysis.csv")
