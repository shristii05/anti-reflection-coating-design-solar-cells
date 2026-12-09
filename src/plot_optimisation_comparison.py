
import matplotlib.pyplot as plt
import numpy as np

# --------------------------------------------------
# 1. Single-layer optimisation results
# --------------------------------------------------

single_methods = [
    "Direct TMM + DE",
    "kNN-assisted"
]

single_reflectance = [
    11.318538,
    11.318806
]

plt.figure(figsize=(8, 5))

bars = plt.bar(
    single_methods,
    single_reflectance
)

plt.ylabel("Weighted Reflectance (%)")
plt.title("Single-Layer ARC Optimisation Comparison")
plt.ylim(11.30, 11.34)
plt.grid(axis="y", alpha=0.3)

for bar, value in zip(bars, single_reflectance):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.001,
        f"{value:.6f}%",
        ha="center",
        fontsize=9
    )

plt.tight_layout()

plt.savefig(
    "results/single_layer_optimisation_comparison.png",
    dpi=300
)

plt.show()


# --------------------------------------------------
# 2. Two-layer optimisation results
# --------------------------------------------------

two_methods = [
    "Direct TMM + DE",
    "Random Search",
    "kNN-assisted"
]

two_reflectance = [
    7.156235,
    7.191782,
    7.157336
]

plt.figure(figsize=(9, 5))

bars = plt.bar(
    two_methods,
    two_reflectance
)

plt.ylabel("Weighted Reflectance (%)")
plt.title("Two-Layer ARC Optimisation Comparison")
plt.ylim(7.14, 7.22)
plt.grid(axis="y", alpha=0.3)

for bar, value in zip(bars, two_reflectance):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.002,
        f"{value:.6f}%",
        ha="center",
        fontsize=9
    )

plt.tight_layout()

plt.savefig(
    "results/two_layer_optimisation_comparison.png",
    dpi=300
)

plt.show()

print("Optimisation comparison completed.")
print("Figures saved in the results folder.")
