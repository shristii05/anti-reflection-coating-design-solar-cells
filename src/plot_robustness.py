
import pandas as pd
import matplotlib.pyplot as plt

# Load robustness results
df = pd.read_csv("results/robustness_analysis.csv")

# Arrange results into a matrix
pivot = df.pivot(
    index="inner_deviation_nm",
    columns="outer_deviation_nm",
    values="weighted_reflectance_percent"
)

plt.figure(figsize=(8, 6))

image = plt.imshow(
    pivot.values,
    origin="lower",
    aspect="auto",
    cmap="viridis"
)

plt.colorbar(
    image,
    label="Weighted Reflectance (%)"
)

plt.xticks(
    range(len(pivot.columns)),
    pivot.columns
)

plt.yticks(
    range(len(pivot.index)),
    pivot.index
)

plt.xlabel("MgF2 Thickness Deviation (nm)")
plt.ylabel("Si3N4 Thickness Deviation (nm)")

plt.title("Two-Layer ARC Thickness Robustness")

for i in range(len(pivot.index)):
    for j in range(len(pivot.columns)):
        plt.text(
            j, i,
            f"{pivot.iloc[i, j]:.3f}",
            ha="center",
            va="center",
            color="white",
            fontsize=8
        )

plt.tight_layout()

plt.savefig(
    "results/robustness_heatmap.png",
    dpi=300
)

plt.show()
