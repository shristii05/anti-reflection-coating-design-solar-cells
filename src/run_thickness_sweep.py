
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tmm import tmm_reflectance


# -----------------------------------------
# 1. Load material and solar data
# -----------------------------------------

data_path = "data/processed/"

silicon = pd.read_csv(data_path + "silicon_green_2008.csv")
mgf2 = pd.read_csv(data_path + "mgf2_dodge_o.csv")
solar = pd.read_csv(data_path + "am1p5g_global_tilt.csv")


# -----------------------------------------
# 2. Common wavelength grid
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

n_mgf2 = np.interp(
    wavelengths,
    mgf2["wavelength_nm"],
    mgf2["n"]
)

n_substrate = n_si + 1j * k_si

solar_irradiance = np.interp(
    wavelengths,
    solar["wavelength_nm"],
    solar["irradiance_W_m2_nm"]
)


# -----------------------------------------
# 3. Solar-weighted reflectance function
# -----------------------------------------

def calculate_weighted_reflectance(thickness_nm):

    reflectance = []

    for i, wavelength in enumerate(wavelengths):

        R = tmm_reflectance(
            wavelength,
            1.0,
            n_mgf2[i],
            thickness_nm,
            n_substrate[i]
        )

        reflectance.append(R)

    reflectance = np.array(reflectance)

    numerator = np.trapezoid(
        reflectance * solar_irradiance,
        wavelengths
    )

    denominator = np.trapezoid(
        solar_irradiance,
        wavelengths
    )

    return numerator / denominator


# -----------------------------------------
# 4. Test different coating thicknesses
# -----------------------------------------

thicknesses = np.arange(90, 120.01, 0.2)

results = []

for thickness in thicknesses:

    weighted_R = calculate_weighted_reflectance(thickness)

    results.append({
        "thickness_nm": thickness,
        "weighted_reflectance": weighted_R * 100
    })


results_df = pd.DataFrame(results)


# -----------------------------------------
# 5. Find the best thickness
# -----------------------------------------

best_index = results_df["weighted_reflectance"].idxmin()

best_thickness = results_df.loc[
    best_index, "thickness_nm"
]

best_reflectance = results_df.loc[
    best_index, "weighted_reflectance"
]

print("\nMGF2 THICKNESS OPTIMISATION")
print("--------------------------------")

print(f"Thickness range tested: {thicknesses[0]}-{thicknesses[-1]} nm")
print(f"Number of configurations: {len(thicknesses)}")

print(f"\nBest thickness: {best_thickness:.0f} nm")
print(f"Minimum weighted reflectance: {best_reflectance:.4f}%")


# -----------------------------------------
# 6. Save results
# -----------------------------------------

results_df.to_csv(
    "results/mgf2_thickness_sweep.csv",
    index=False
)


# -----------------------------------------
# 7. Plot thickness vs reflectance
# -----------------------------------------

plt.figure(figsize=(10, 6))

plt.plot(
    results_df["thickness_nm"],
    results_df["weighted_reflectance"],
    marker="o",
    markersize=3,
    label="MgF2 coating"
)

plt.scatter(
    best_thickness,
    best_reflectance,
    color="red",
    label=f"Best thickness: {best_thickness:.0f} nm",
    zorder=5
)

plt.xlabel("MgF2 Coating Thickness (nm)")
plt.ylabel("Solar-Weighted Reflectance (%)")

plt.title("Fine Optimization of MgF2 Coating Thickness")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    "results/mgf2_thickness_optimisation.png",
    dpi=300
)

plt.show()
