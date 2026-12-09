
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
    "MgF2": {
        "data": pd.read_csv(data_path + "mgf2_dodge_o.csv"),
        "range": (90, 120)
    },
    "SiO2": {
        "data": pd.read_csv(data_path + "silica_malitson.csv"),
        "range": (85, 115)
    },
    "Si3N4": {
        "data": pd.read_csv(data_path + "silicon_nitride_luke.csv"),
        "range": (55, 85)
    }
}


# -----------------------------------------
# 2. Prepare wavelength grid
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
# 3. Weighted reflectance calculation
# -----------------------------------------

def calculate_weighted_reflectance(n_coating, thickness):

    reflectance = []

    for i, wavelength in enumerate(wavelengths):

        R = tmm_reflectance(
            wavelength,
            1.0,
            n_coating[i],
            thickness,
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
# 4. Fine optimisation
# -----------------------------------------

all_results = []
best_results = []

for name, info in materials.items():

    material_data = info["data"]

    n_coating = np.interp(
        wavelengths,
        material_data["wavelength_nm"],
        material_data["n"]
    )

    start, end = info["range"]

    thicknesses = np.round(
        np.arange(start, end + 0.001, 0.2),
        1
    )

    material_results = []

    for thickness in thicknesses:

        weighted_R = calculate_weighted_reflectance(
            n_coating,
            thickness
        )

        material_results.append({
            "material": name,
            "thickness_nm": thickness,
            "weighted_reflectance": weighted_R * 100
        })

    material_df = pd.DataFrame(material_results)

    all_results.append(material_df)

    best_row = material_df.loc[
        material_df["weighted_reflectance"].idxmin()
    ]

    best_results.append(best_row)

    print(f"\n{name}")
    print("-" * 30)
    print(f"Search range: {start}-{end} nm")
    print(f"Best thickness: {best_row['thickness_nm']:.1f} nm")
    print(
        f"Minimum weighted reflectance: "
        f"{best_row['weighted_reflectance']:.4f}%"
    )


# -----------------------------------------
# 5. Save results
# -----------------------------------------

all_results_df = pd.concat(
    all_results,
    ignore_index=True
)

best_results_df = pd.DataFrame(best_results)

all_results_df.to_csv(
    "results/refined_material_results.csv",
    index=False
)

best_results_df = best_results_df.sort_values(
    "weighted_reflectance"
)

best_results_df.to_csv(
    "results/refined_material_ranking.csv",
    index=False
)


# -----------------------------------------
# 6. Plot refined optimisation curves
# -----------------------------------------

plt.figure(figsize=(10, 6))

for name in materials.keys():

    subset = all_results_df[
        all_results_df["material"] == name
    ]

    plt.plot(
        subset["thickness_nm"],
        subset["weighted_reflectance"],
        label=name
    )

for _, row in best_results_df.iterrows():

    plt.scatter(
        row["thickness_nm"],
        row["weighted_reflectance"],
        s=55
    )

plt.xlabel("Coating Thickness (nm)")
plt.ylabel("Solar-Weighted Reflectance (%)")
plt.title("Fine Optimization of Single-Layer Coatings")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    "results/refined_material_comparison.png",
    dpi=300
)

plt.show()


# -----------------------------------------
# 7. Final ranking
# -----------------------------------------

print("\nFINAL REFINED MATERIAL RANKING")
print("=" * 45)

for rank, (_, row) in enumerate(
    best_results_df.iterrows(), start=1
):

    print(
        f"{rank}. {row['material']}: "
        f"{row['weighted_reflectance']:.4f}% "
        f"at {row['thickness_nm']:.1f} nm"
    )
