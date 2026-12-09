
import numpy as np
import matplotlib.pyplot as plt

# Model evaluation results
models = ["Ridge", "kNN"]

single_r2 = [0.264384, 0.999998]
two_r2 = [0.835679, 0.999717]

single_rmse = [4.252124, 0.006399]
two_rmse = [3.941398, 0.163708]

single_mae = [3.572750, 0.003274]
two_mae = [2.826375, 0.087618]


# --------------------------------------------------
# 1. R2 comparison
# --------------------------------------------------

x = np.arange(len(models))
width = 0.35

plt.figure(figsize=(8, 5))

plt.bar(
    x - width / 2,
    single_r2,
    width,
    label="Single-layer"
)

plt.bar(
    x + width / 2,
    two_r2,
    width,
    label="Two-layer"
)

plt.xticks(x, models)
plt.ylabel("Test R²")
plt.title("Ridge vs kNN: R² Comparison")
plt.ylim(0, 1.1)
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/ml_r2_comparison.png",
    dpi=300
)

plt.show()


# --------------------------------------------------
# 2. RMSE comparison
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.bar(
    x - width / 2,
    single_rmse,
    width,
    label="Single-layer"
)

plt.bar(
    x + width / 2,
    two_rmse,
    width,
    label="Two-layer"
)

plt.xticks(x, models)
plt.ylabel("RMSE (percentage points)")
plt.title("Ridge vs kNN: RMSE Comparison")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/ml_rmse_comparison.png",
    dpi=300
)

plt.show()


# --------------------------------------------------
# 3. MAE comparison
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.bar(
    x - width / 2,
    single_mae,
    width,
    label="Single-layer"
)

plt.bar(
    x + width / 2,
    two_mae,
    width,
    label="Two-layer"
)

plt.xticks(x, models)
plt.ylabel("MAE (percentage points)")
plt.title("Ridge vs kNN: MAE Comparison")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/ml_mae_comparison.png",
    dpi=300
)

plt.show()

print("ML performance comparison completed.")
print("Figures saved in the results folder.")
