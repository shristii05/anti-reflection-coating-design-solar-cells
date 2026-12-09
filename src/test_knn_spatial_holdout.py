
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

TARGET = "weighted_reflectance_percent"


def evaluate(df, categorical, numerical, name):
    # Hold out a central thickness region.
    # Training uses values outside this region.
    # Testing uses values inside it.

    if len(numerical) == 1:
        thickness = numerical[0]
        test_mask = df[thickness].between(90, 120)

    else:
        outer = numerical[0]
        inner = numerical[1]

        test_mask = (
            df[outer].between(90, 120)
            & df[inner].between(90, 120)
        )

    train = df[~test_mask]
    test = df[test_mask]

    X_train = train[categorical + numerical]
    X_test = test[categorical + numerical]

    y_train = train[TARGET]
    y_test = test[TARGET]

    preprocessor = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("numerical", StandardScaler(), numerical)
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

    print(f"\n{name} SPATIAL HOLDOUT TEST")
    print("=" * 45)
    print("Training samples:", len(train))
    print("Testing samples:", len(test))
    print("Test R2:", round(r2_score(y_test, predictions), 6))
    print("RMSE:", round(np.sqrt(mean_squared_error(y_test, predictions)), 6))
    print("MAE:", round(mean_absolute_error(y_test, predictions), 6))


single = pd.read_csv("data/processed/single_layer_dataset.csv")

evaluate(
    single,
    ["material"],
    ["thickness_nm"],
    "Single Layer"
)

two = pd.read_csv("data/processed/two_layer_dataset.csv")

evaluate(
    two,
    ["outer_material", "inner_material"],
    ["outer_thickness_nm", "inner_thickness_nm"],
    "Two Layer"
)
