
import numpy as np
import pandas as pd
import time

from tmm import tmm_reflectance, tmm_multilayer_reflectance


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

DATA_PATH = "data/processed/"
OUTPUT_PATH = "data/processed/"

RANDOM_SEED = 42

N_SINGLE = 10_000
N_TWO_LAYER = 20_000

WAVELENGTHS = np.arange(310, 1451, 5, dtype=float)

rng = np.random.default_rng(RANDOM_SEED)


# --------------------------------------------------
# 2. Load optical and solar data
# --------------------------------------------------

silicon = pd.read_csv(DATA_PATH + "silicon_green_2008.csv")
solar = pd.read_csv(DATA_PATH + "am1p5g_global_tilt.csv")

material_files = {
    "MgF2": "mgf2_dodge_o.csv",
    "SiO2": "silica_malitson.csv",
    "Si3N4": "silicon_nitride_luke.csv"
}

materials = {}

for name, filename in material_files.items():

    data = pd.read_csv(DATA_PATH + filename)

    materials[name] = np.interp(
        WAVELENGTHS,
        data["wavelength_nm"],
        data["n"]
    )


# Silicon has a complex refractive index n + ik.
n_si = np.interp(
    WAVELENGTHS,
    silicon["wavelength_nm"],
    silicon["n"]
)

k_si = np.interp(
    WAVELENGTHS,
    silicon["wavelength_nm"],
    silicon["k"]
)

n_substrate = n_si + 1j * k_si


# AM1.5G global-tilt irradiance.
solar_irradiance = np.interp(
    WAVELENGTHS,
    solar["wavelength_nm"],
    solar["irradiance_W_m2_nm"]
)

solar_denominator = np.trapezoid(
    solar_irradiance,
    WAVELENGTHS
)


# --------------------------------------------------
# 3. Calculate solar-weighted reflectance
# --------------------------------------------------

def calculate_weighted_reflectance(layers):

    reflectance = np.empty(len(WAVELENGTHS))

    for i, wavelength in enumerate(WAVELENGTHS):

        layer_indices = [
            (materials[name][i], thickness)
            for name, thickness in layers
        ]

        if len(layers) == 1:

            n_layer, thickness = layer_indices[0]

            R = tmm_reflectance(
                wavelength,
                1.0,
                n_layer,
                thickness,
                n_substrate[i]
            )

        else:

            R = tmm_multilayer_reflectance(
                wavelength,
                1.0,
                layer_indices,
                n_substrate[i]
            )

        reflectance[i] = R

    numerator = np.trapezoid(
        reflectance * solar_irradiance,
        WAVELENGTHS
    )

    return (numerator / solar_denominator) * 100


# --------------------------------------------------
# 4. Generate single-layer dataset
# --------------------------------------------------

print("\nGenerating single-layer dataset...")

start_time = time.time()

single_materials = list(materials.keys())

# Distribute 10,000 samples as evenly as possible.
single_counts = {
    name: N_SINGLE // len(single_materials)
    for name in single_materials
}

for name in single_materials[:N_SINGLE % len(single_materials)]:
    single_counts[name] += 1

single_rows = []
completed = 0

for material, count in single_counts.items():

    thicknesses = rng.uniform(20, 200, count)

    for thickness in thicknesses:

        weighted_R = calculate_weighted_reflectance([
            (material, thickness)
        ])

        single_rows.append({
            "material": material,
            "thickness_nm": thickness,
            "weighted_reflectance_percent": weighted_R
        })

        completed += 1

        if completed % 500 == 0:
            print(f"Single-layer: {completed}/{N_SINGLE}")

single_df = pd.DataFrame(single_rows)

single_df = single_df.sample(
    frac=1,
    random_state=RANDOM_SEED
).reset_index(drop=True)

single_df.to_csv(
    OUTPUT_PATH + "single_layer_dataset.csv",
    index=False
)

print(f"Single-layer dataset saved: {len(single_df)} rows")


# --------------------------------------------------
# 5. Generate two-layer dataset
# --------------------------------------------------

print("\nGenerating two-layer dataset...")

two_start_time = time.time()

# Six ordered combinations.
combinations = [
    (outer, inner)
    for outer in materials
    for inner in materials
    if outer != inner
]

# Distribute 20,000 samples evenly across six combinations.
pair_counts = {
    pair: N_TWO_LAYER // len(combinations)
    for pair in combinations
}

for pair in combinations[:N_TWO_LAYER % len(combinations)]:
    pair_counts[pair] += 1

two_rows = []
completed = 0

for (outer, inner), count in pair_counts.items():

    outer_thicknesses = rng.uniform(20, 180, count)
    inner_thicknesses = rng.uniform(20, 180, count)

    for outer_t, inner_t in zip(
        outer_thicknesses,
        inner_thicknesses
    ):

        weighted_R = calculate_weighted_reflectance([
            (outer, outer_t),
            (inner, inner_t)
        ])

        two_rows.append({
            "outer_material": outer,
            "outer_thickness_nm": outer_t,
            "inner_material": inner,
            "inner_thickness_nm": inner_t,
            "weighted_reflectance_percent": weighted_R
        })

        completed += 1

        if completed % 500 == 0:
            print(f"Two-layer: {completed}/{N_TWO_LAYER}")

two_df = pd.DataFrame(two_rows)

two_df = two_df.sample(
    frac=1,
    random_state=RANDOM_SEED
).reset_index(drop=True)

two_df.to_csv(
    OUTPUT_PATH + "two_layer_dataset.csv",
    index=False
)

print(f"Two-layer dataset saved: {len(two_df)} rows")


# --------------------------------------------------
# 6. Final summary
# --------------------------------------------------

print("\nDATASET GENERATION COMPLETE")
print("=" * 45)

print(f"Single-layer samples: {len(single_df)}")
print(f"Two-layer samples: {len(two_df)}")

print("\nSingle-layer material distribution:")
print(single_df["material"].value_counts())

print("\nTwo-layer combination distribution:")
print(
    two_df.groupby(
        ["outer_material", "inner_material"]
    ).size()
)

print("\nSingle-layer reflectance range:")
print(
    single_df["weighted_reflectance_percent"].describe()
)

print("\nTwo-layer reflectance range:")
print(
    two_df["weighted_reflectance_percent"].describe()
)

print(f"\nSingle-layer time: {time.time() - start_time:.1f} seconds")
print(f"Two-layer time: {time.time() - two_start_time:.1f} seconds")
