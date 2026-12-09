
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tmm import (
    tmm_reflectance,
    tmm_multilayer_reflectance
)

# --------------------------------------------------
# 1. Load optical data
# --------------------------------------------------

silicon = pd.read_csv(
    "data/processed/silicon_green_2008.csv"
)

mgf2 = pd.read_csv(
    "data/processed/mgf2_dodge_o.csv"
)

si3n4 = pd.read_csv(
    "data/processed/silicon_nitride_luke.csv"
)

# Wavelength range: 310–1450 nm
wavelengths = np.arange(310, 1451, 5)

# Interpolate optical constants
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

mgf2_n = np.interp(
    wavelengths,
    mgf2["wavelength_nm"],
    mgf2["n"]
)

si3n4_n = np.interp(
    wavelengths,
    si3n4["wavelength_nm"],
    si3n4["n"]
)

silicon_complex = si_n + 1j * si_k

# --------------------------------------------------
# 2. Define optimised coating thicknesses
# --------------------------------------------------

single_thickness = 68.681531

outer_thickness = 100.985545
inner_thickness = 65.726829

# --------------------------------------------------
# 3. Calculate bare silicon reflectance
# --------------------------------------------------

bare_reflectance = np.array([
    abs((1.0 - n_si) / (1.0 + n_si)) ** 2
    for n_si in silicon_complex
]) * 100

# --------------------------------------------------
# 4. Calculate single-layer Si3N4 reflectance
# --------------------------------------------------

single_reflectance = np.array([
    tmm_reflectance(
        wavelength,
        1.0,
        complex(n_layer),
        single_thickness,
        complex(n_si)
    )
    for wavelength, n_layer, n_si
    in zip(wavelengths, si3n4_n, silicon_complex)
]) * 100

# --------------------------------------------------
# 5. Calculate two-layer MgF2 / Si3N4 reflectance
# --------------------------------------------------

two_layer_reflectance = np.array([
    tmm_multilayer_reflectance(
        wavelength,
        1.0,
        [
            (complex(n_outer), outer_thickness),
            (complex(n_inner), inner_thickness)
        ],
        complex(n_si)
    )
    for wavelength, n_outer, n_inner, n_si
    in zip(
        wavelengths,
        mgf2_n,
        si3n4_n,
        silicon_complex
    )
]) * 100

# --------------------------------------------------
# 6. Plot reflectance spectra
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.plot(
    wavelengths,
    bare_reflectance,
    label="Bare Silicon",
    linewidth=2
)

plt.plot(
    wavelengths,
    single_reflectance,
    label="Single-layer Si3N4",
    linewidth=2
)

plt.plot(
    wavelengths,
    two_layer_reflectance,
    label="Two-layer MgF2 / Si3N4",
    linewidth=2
)

plt.xlabel("Wavelength (nm)", fontsize=12)
plt.ylabel("Reflectance (%)", fontsize=12)

plt.title(
    "Reflectance Spectra of Optimised ARC Designs",
    fontsize=14
)

plt.xlim(310, 1450)
plt.ylim(bottom=0)

plt.grid(True, alpha=0.3)
plt.legend()

plt.tight_layout()

# Save figure
plt.savefig(
    "results/reflectance_spectra.png",
    dpi=300
)

plt.show()

print("Reflectance spectrum comparison completed.")
print("Figure saved to results/reflectance_spectra.png")
