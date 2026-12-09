
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


TARGET = "weighted_reflectance_percent"


def evaluate(df, categorical, numerical, groups, name):

    X = df[categorical + numerical]
    y = df[TARGET]

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    preprocessor = ColumnTransformer([
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical
        ),
        (
            "numerical",
            StandardScaler(),
            numerical
        )
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("knn", KNeighborsRegressor(
            n_neighbors=5,
            weights="distance"
        ))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print(f"\n{name} REGION-HOLDOUT TEST")
    print("=" * 45)

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))
    print(f"Test R2: {r2_score(y_test, predictions):.6f}")

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    mae = mean_absolute_error(y_test, predictions)

    print(f"Test RMSE: {rmse:.6f} percentage points")
    print(f"Test MAE: {mae:.6f} percentage points")


# -----------------------------------------
# Single-layer region holdout
# -----------------------------------------

single = pd.read_csv(
    "data/processed/single_layer_dataset.csv"
)

single_groups = (
    single["material"].astype(str)
    + "_"
    + (single["thickness_nm"] // 10).astype(int).astype(str)
)

evaluate(
    single,
    ["material"],
    ["thickness_nm"],
    single_groups,
    "Single Layer"
)


# -----------------------------------------
# Two-layer region holdout
# -----------------------------------------

two = pd.read_csv(
    "data/processed/two_layer_dataset.csv"
)

two_groups = (
    two["outer_material"].astype(str)
    + "_"
    + two["inner_material"].astype(str)
    + "_"
    + (two["outer_thickness_nm"] // 10).astype(int).astype(str)
    + "_"
    + (two["inner_thickness_nm"] // 10).astype(int).astype(str)
)

evaluate(
    two,
    ["outer_material", "inner_material"],
    ["outer_thickness_nm", "inner_thickness_nm"],
    two_groups,
    "Two Layer"
)
