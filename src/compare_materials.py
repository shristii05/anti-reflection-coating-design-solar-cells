
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tmm import tmm_reflectance


# -----------------------------------------
# 1. Load datasets
# -----------------------------------------

data_path = "data/processed/"

silicon = pd.read_csv(data_path + "silicon_green_2008.csv")
solar = pd.read_csv(data_path + "am1p5g_global_tilt.csv")

materials = {
    "MgF2": pd.read_csv(data_path + "mgf2_dodge_o.csv"),
    "SiO2": pd.read_csv(data_path + "silica_malitson.csv"),
    "Si3N4": pd.read_csv(data_path + "silicon_nitride_luke.csv")
}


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

n_substrate = n_si + 1j * k_si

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
# 3. Calculate weighted reflectance
# -----------------------------------------

def calculate_weighted_reflectance(n_coating, thickness_nm):

    reflectance = []

    for i, wavelength in enumerate(wavelengths):

        R = tmm_reflectance(
            wavelength,
            1.0,
            n_coating[i],
            thickness_nm,
            n_substrate[i]
        )

        reflectance.append(R)

    reflectance = np.array(reflectance)

    numerator = np.trapezoid(
        reflectance * solar_irradiance,
        wavelengths
    )

    return numerator / solar_denominator


# -----------------------------------------
# 4. Optimise each material
# -----------------------------------------

thicknesses = np.arange(20, 251, 2)

all_results = []
best_results = []

for material_name, material_data in materials.items():

    n_coating = np.interp(
        wavelengths,
        material_data["wavelength_nm"],
        material_data["n"]
    )

    material_results = []

    for thickness in thicknesses:

        weighted_R = calculate_weighted_reflectance(
            n_coating,
            thickness
        )

        material_results.append({
            "material": material_name,
            "thickness_nm": thickness,
            "weighted_reflectance": weighted_R * 100
        })

    material_df = pd.DataFrame(material_results)

    all_results.append(material_df)

    best_row = material_df.loc[
        material_df["weighted_reflectance"].idxmin()
    ]

    best_results.append(best_row)

    print(f"\n{material_name}")
    print("-" * 30)
    print(f"Best thickness: {best_row['thickness_nm']:.0f} nm")
    print(
        f"Minimum weighted reflectance: "
        f"{best_row['weighted_reflectance']:.4f}%"
    )


# -----------------------------------------
# 5. Save comparison results
# -----------------------------------------

all_results_df = pd.concat(
    all_results,
    ignore_index=True
)

best_results_df = pd.DataFrame(best_results)

all_results_df.to_csv(
    "results/material_thickness_comparison.csv",
    index=False
)

best_results_df.to_csv(
    "results/best_materials.csv",
    index=False
)


# -----------------------------------------
# 6. Plot comparison
# -----------------------------------------

plt.figure(figsize=(10, 6))

for material_name in materials.keys():

    subset = all_results_df[
        all_results_df["material"] == material_name
    ]

    plt.plot(
        subset["thickness_nm"],
        subset["weighted_reflectance"],
        label=material_name
    )

for _, row in best_results_df.iterrows():

    plt.scatter(
        row["thickness_nm"],
        row["weighted_reflectance"],
        s=55
    )

plt.xlabel("Coating Thickness (nm)")
plt.ylabel("Solar-Weighted Reflectance (%)")

plt.title("Single-Layer Coating Material Comparison")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    "results/material_comparison.png",
    dpi=300
)

plt.show()


# -----------------------------------------
# 7. Print final ranking
# -----------------------------------------

print("\nFINAL MATERIAL RANKING")
print("=" * 40)

best_results_df = best_results_df.sort_values(
    "weighted_reflectance"
)

for rank, (_, row) in enumerate(
    best_results_df.iterrows(), start=1
):

    print(
        f"{rank}. {row['material']}: "
        f"{row['weighted_reflectance']:.4f}% "
        f"at {row['thickness_nm']:.0f} nm"
    )

