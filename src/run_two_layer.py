
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tmm import tmm_multilayer_reflectance


# -----------------------------------------
# 1. Load optical and solar datasets
# -----------------------------------------

data_path = "data/processed/"

silicon = pd.read_csv(data_path + "silicon_green_2008.csv")
solar = pd.read_csv(data_path + "am1p5g_global_tilt.csv")

mgf2 = pd.read_csv(data_path + "mgf2_dodge_o.csv")
si3n4 = pd.read_csv(data_path + "silicon_nitride_luke.csv")


# -----------------------------------------
# 2. Prepare common wavelength grid
# -----------------------------------------

wavelengths = np.arange(310, 1451, 5)

n_si = np.interp(
    wavelengths,
    silicon["wavelength_nm"],
    silicon["n"]
)

k_si = np.interp(
    wavelengths,
    silicon["wavelength_nm"],
    silicon["k"]
)

n_substrate = n_si + 1j * k_si

n_mgf2 = np.interp(
    wavelengths,
    mgf2["wavelength_nm"],
    mgf2["n"]
)

n_si3n4 = np.interp(
    wavelengths,
    si3n4["wavelength_nm"],
    si3n4["n"]
)

solar_irradiance = np.interp(
    wavelengths,
    solar["wavelength_nm"],
    solar["irradiance_W_m2_nm"]
)

solar_denominator = np.trapezoid(
    solar_irradiance,
    wavelengths
)


# -----------------------------------------
# 3. Calculate solar-weighted reflectance
# -----------------------------------------

def calculate_weighted_reflectance(
    mgf2_thickness,
    si3n4_thickness
):

    reflectance = []

    for i, wavelength in enumerate(wavelengths):

        layers = [
            (n_mgf2[i], mgf2_thickness),
            (n_si3n4[i], si3n4_thickness)
        ]

        R = tmm_multilayer_reflectance(
            wavelength,
            1.0,
            layers,
            n_substrate[i]
        )

        reflectance.append(R)

    reflectance = np.array(reflectance)

    weighted_R = np.trapezoid(
        reflectance * solar_irradiance,
        wavelengths
    ) / solar_denominator

    return weighted_R * 100


# -----------------------------------------
# 4. Thickness search
# -----------------------------------------

mgf2_thicknesses = np.arange(80, 121, 1)
si3n4_thicknesses = np.arange(45, 86, 1)

results = []

best_reflectance = float("inf")
best_mgf2 = None
best_si3n4 = None

print("\nTWO-LAYER COATING OPTIMISATION")
print("-" * 40)

total = len(mgf2_thicknesses) * len(si3n4_thicknesses)
count = 0

for d_mgf2 in mgf2_thicknesses:

    for d_si3n4 in si3n4_thicknesses:

        weighted_R = calculate_weighted_reflectance(
            d_mgf2,
            d_si3n4
        )

        results.append({
            "MgF2_thickness_nm": d_mgf2,
            "Si3N4_thickness_nm": d_si3n4,
            "weighted_reflectance": weighted_R
        })

        if weighted_R < best_reflectance:

            best_reflectance = weighted_R
            best_mgf2 = d_mgf2
            best_si3n4 = d_si3n4

        count += 1

print(f"Configurations tested: {count}")


# -----------------------------------------
# 5. Save results
# -----------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    "results/two_layer_results.csv",
    index=False
)

print("\nBEST TWO-LAYER CONFIGURATION")
print("-" * 40)

print(f"Outer MgF2 thickness: {best_mgf2} nm")
print(f"Inner Si3N4 thickness: {best_si3n4} nm")

print(
    f"Minimum weighted reflectance: "
    f"{best_reflectance:.4f}%"
)


# -----------------------------------------
# 6. Compare against single-layer baseline
# -----------------------------------------

single_layer_baseline = 11.3186

improvement = (
    (single_layer_baseline - best_reflectance)
    / single_layer_baseline
) * 100

print("\nCOMPARISON WITH SINGLE-LAYER Si3N4")
print("-" * 40)

print(
    f"Single-layer reflectance: "
    f"{single_layer_baseline:.4f}%"
)

print(
    f"Two-layer reflectance: "
    f"{best_reflectance:.4f}%"
)

print(
    f"Relative improvement: {improvement:.2f}%"
)


# -----------------------------------------
# 7. Create heatmap
# -----------------------------------------

matrix = results_df.pivot(
    index="Si3N4_thickness_nm",
    columns="MgF2_thickness_nm",
    values="weighted_reflectance"
)

plt.figure(figsize=(10, 7))

plt.imshow(
    matrix.values,
    origin="lower",
    aspect="auto",
    extent=[
        mgf2_thicknesses.min(),
        mgf2_thicknesses.max(),
        si3n4_thicknesses.min(),
        si3n4_thicknesses.max()
    ],
    cmap="viridis"
)

plt.colorbar(
    label="Solar-Weighted Reflectance (%)"
)

plt.scatter(
    best_mgf2,
    best_si3n4,
    color="red",
    marker="*",
    s=180,
    label="Best configuration"
)

plt.xlabel("Outer MgF2 Thickness (nm)")
plt.ylabel("Inner Si3N4 Thickness (nm)")

plt.title("Two-Layer Anti-Reflection Coating Optimisation")

plt.legend()
plt.tight_layout()

plt.savefig(
    "results/two_layer_heatmap.png",
    dpi=300
)

plt.show()
