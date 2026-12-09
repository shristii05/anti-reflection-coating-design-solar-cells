
import numpy as np
import pandas as pd

single = pd.read_csv("data/processed/single_layer_dataset.csv")
two = pd.read_csv("data/processed/two_layer_dataset.csv")

target = "weighted_reflectance_percent"

print("SINGLE-LAYER DATASET")
print("=" * 40)

print("Shape:", single.shape)
print("Missing values:", single.isnull().sum().sum())
print("Non-finite values:", 
      not np.isfinite(single.select_dtypes(include="number")).all().all())

print("Thickness range:",
      single["thickness_nm"].min(),
      "to",
      single["thickness_nm"].max())

print("Reflectance range:",
      single[target].min(),
      "to",
      single[target].max())

print("Duplicate rows:", single.duplicated().sum())

assert len(single) == 10000
assert single.isnull().sum().sum() == 0
assert np.isfinite(single.select_dtypes(include="number")).all().all()
assert single["thickness_nm"].between(20, 200).all()
assert single[target].between(0, 100).all()


print("\nTWO-LAYER DATASET")
print("=" * 40)

print("Shape:", two.shape)
print("Missing values:", two.isnull().sum().sum())
print("Non-finite values:",
      not np.isfinite(two.select_dtypes(include="number")).all().all())

print("Outer thickness range:",
      two["outer_thickness_nm"].min(),
      "to",
      two["outer_thickness_nm"].max())

print("Inner thickness range:",
      two["inner_thickness_nm"].min(),
      "to",
      two["inner_thickness_nm"].max())

print("Reflectance range:",
      two[target].min(),
      "to",
      two[target].max())

print("Duplicate rows:", two.duplicated().sum())

print("\nMaterial combinations:")
print(two.groupby(
    ["outer_material", "inner_material"]
).size())

assert len(two) == 20000
assert two.isnull().sum().sum() == 0
assert np.isfinite(two.select_dtypes(include="number")).all().all()
assert two["outer_thickness_nm"].between(20, 180).all()
assert two["inner_thickness_nm"].between(20, 180).all()
assert two[target].between(0, 100).all()

assert (two["outer_material"] != two["inner_material"]).all()

print("\nALL DATASET VALIDATION CHECKS PASSED!")
