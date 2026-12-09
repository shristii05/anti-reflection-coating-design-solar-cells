
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tmm import tmm_reflectance


# -----------------------------------------
# 1. Load processed material data
# -----------------------------------------

data_path = "data/processed/"

silicon = pd.read_csv(data_path + "silicon_green_2008.csv")
mgf2 = pd.read_csv(data_path + "mgf2_dodge_o.csv")
solar = pd.read_csv(data_path + "am1p5g_global_tilt.csv")


# -----------------------------------------
# 2. Define common wavelength range
# -----------------------------------------

wavelengths = np.arange(310, 1451, 5)

# Interpolate refractive indices onto our grid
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

# Complex refractive index of silicon
n_substrate = n_si + 1j * k_si


# -----------------------------------------
# 3. Calculate reflectance
# -----------------------------------------

bare_reflectance = []
coated_reflectance = []

# Quarter-wave thickness at 600 nm
reference_wavelength = 600
reference_n = np.interp(
    reference_wavelength,
    mgf2["wavelength_nm"],
    mgf2["n"]
)

thickness = reference_wavelength / (4 * reference_n)

for i, wavelength in enumerate(wavelengths):

    # Bare silicon: no coating
    bare = tmm_reflectance(
        wavelength,
        1.0,
        n_mgf2[i],
        0,
        n_substrate[i]
    )

    # Silicon with MgF2 coating
    coated = tmm_reflectance(
        wavelength,
        1.0,
        n_mgf2[i],
        thickness,
        n_substrate[i]
    )

    bare_reflectance.append(bare)
    coated_reflectance.append(coated)


bare_reflectance = np.array(bare_reflectance)
coated_reflectance = np.array(coated_reflectance)


# -----------------------------------------
# 4. Calculate solar-weighted reflectance
# -----------------------------------------

solar_irradiance = np.interp(
    wavelengths,
    solar["wavelength_nm"],
    solar["irradiance_W_m2_nm"]
)

def weighted_reflectance(reflectance):
    numerator = np.trapezoid(
        reflectance * solar_irradiance,
        wavelengths
    )

    denominator = np.trapezoid(
        solar_irradiance,
        wavelengths
    )

    return numerator / denominator


bare_weighted = weighted_reflectance(bare_reflectance)
coated_weighted = weighted_reflectance(coated_reflectance)


# -----------------------------------------
# 5. Print results
# -----------------------------------------

print("\nSINGLE-LAYER MgF2 COATING SIMULATION")
print("------------------------------------")

print(f"Reference wavelength: {reference_wavelength} nm")
print(f"MgF2 coating thickness: {thickness:.2f} nm")

print(f"\nBare silicon weighted reflectance: {bare_weighted * 100:.2f}%")
print(f"Coated silicon weighted reflectance: {coated_weighted * 100:.2f}%")

reduction = (
    (bare_weighted - coated_weighted)
    / bare_weighted
) * 100

print(f"Relative reduction: {reduction:.2f}%")


# -----------------------------------------
# 6. Plot reflectance spectra
# -----------------------------------------

plt.figure(figsize=(10, 6))

plt.plot(
    wavelengths,
    bare_reflectance * 100,
    label="Bare Silicon"
)

plt.plot(
    wavelengths,
    coated_reflectance * 100,
    label="MgF2 Coated Silicon"
)

plt.xlabel("Wavelength (nm)")
plt.ylabel("Reflectance (%)")
plt.title("Reflectance Spectrum: Bare vs MgF2-Coated Silicon")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("results/single_layer_comparison.png", dpi=300)
plt.show()
