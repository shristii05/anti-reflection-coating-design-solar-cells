
import numpy as np
import pandas as pd

from tmm import tmm_multilayer_reflectance

data_path = "data/processed/"

silicon = pd.read_csv(data_path + "silicon_green_2008.csv")
mgf2 = pd.read_csv(data_path + "mgf2_dodge_o.csv")
si3n4 = pd.read_csv(data_path + "silicon_nitride_luke.csv")
solar = pd.read_csv(data_path + "am1p5g_global_tilt.csv")

# Test the best configuration found previously
mgf2_thickness = 101
si3n4_thickness = 66


def calculate_weighted_reflectance(step):

    wavelengths = np.arange(310, 1450 + step, step)

    n_si = np.interp(
        wavelengths, silicon.wavelength_nm, silicon.n
    )
    k_si = np.interp(
        wavelengths, silicon.wavelength_nm, silicon.k
    )

    n_mgf2 = np.interp(
        wavelengths, mgf2.wavelength_nm, mgf2.n
    )
    n_si3n4 = np.interp(
        wavelengths, si3n4.wavelength_nm, si3n4.n
    )

    irradiance = np.interp(
        wavelengths,
        solar.wavelength_nm,
        solar.irradiance_W_m2_nm
    )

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
            n_si[i] + 1j * k_si[i]
        )

        reflectance.append(R)

    reflectance = np.array(reflectance)

    numerator = np.trapezoid(
        reflectance * irradiance, wavelengths
    )
    denominator = np.trapezoid(
        irradiance, wavelengths
    )

    return numerator / denominator * 100


R_5nm = calculate_weighted_reflectance(5)
R_1nm = calculate_weighted_reflectance(1)

print("SAMPLING CONVERGENCE TEST")
print("-------------------------")
print(f"5 nm weighted reflectance: {R_5nm:.6f}%")
print(f"1 nm weighted reflectance: {R_1nm:.6f}%")
print(f"Absolute difference: {abs(R_5nm - R_1nm):.6f} percentage points")
print(
    f"Relative difference: "
    f"{abs(R_5nm - R_1nm) / abs(R_1nm) * 100:.6f}%"
)
