
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


os.makedirs("results/models", exist_ok=True)

TARGET = "weighted_reflectance_percent"

cv = KFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)


def train_model(df, categorical_features, numerical_features, name):

    X = df[categorical_features + numerical_features]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            ),
            (
                "numerical",
                StandardScaler(),
                numerical_features
            )
        ]
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("knn", KNeighborsRegressor())
    ])

    param_grid = {
        "knn__n_neighbors": [5, 11, 21],
        "knn__weights": ["uniform", "distance"]
    }

    search = GridSearchCV(
        pipeline,
        param_grid,
        scoring="r2",
        cv=cv,
        n_jobs=-1,
        verbose=1
    )

    search.fit(X_train, y_train)

    best_model = search.best_estimator_

    predictions = best_model.predict(X_test)

    r2 = r2_score(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    print(f"\n{name} KNN REGRESSION")
    print("=" * 45)

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))
    print("Best parameters:", search.best_params_)
    print(f"Best CV R2: {search.best_score_:.4f}")

    print(f"Test R2: {r2:.4f}")
    print(f"Test RMSE: {rmse:.4f} percentage points")
    print(f"Test MAE: {mae:.4f} percentage points")

    joblib.dump(
        best_model,
        f"results/models/{name.lower()}_knn.pkl"
    )

    return {
        "model": name,
        "best_parameters": str(search.best_params_),
        "cv_r2": search.best_score_,
        "test_r2": r2,
        "test_rmse": rmse,
        "test_mae": mae
    }


# Load datasets

single = pd.read_csv(
    "data/processed/single_layer_dataset.csv"
)

two = pd.read_csv(
    "data/processed/two_layer_dataset.csv"
)


# Single-layer model

single_results = train_model(
    single,
    ["material"],
    ["thickness_nm"],
    "Single Layer"
)


# Two-layer model

two_results = train_model(
    two,
    ["outer_material", "inner_material"],
    ["outer_thickness_nm", "inner_thickness_nm"],
    "Two Layer"
)


# Save metrics

results = pd.DataFrame([
    single_results,
    two_results
])

results.to_csv(
    "results/knn_model_metrics.csv",
    index=False
)

print("\nKNN REGRESSION SUMMARY")
print("=" * 45)
print(results.to_string(index=False))

print("\nModels saved in results/models/")
print("Metrics saved in results/knn_model_metrics.csv")
