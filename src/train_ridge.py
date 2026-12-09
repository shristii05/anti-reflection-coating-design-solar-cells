
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

os.makedirs("results/models", exist_ok=True)

TARGET = "weighted_reflectance_percent"

ALPHAS = [0.01, 0.1, 1, 10, 100]

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# --------------------------------------------------
# 2. Model training and evaluation function
# --------------------------------------------------

def train_model(df, categorical_features, numerical_features, name):

    X = df[categorical_features + numerical_features]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    # Preprocessing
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

    # Complete pipeline
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("ridge", Ridge())
    ])

    # Hyperparameter tuning
    search = GridSearchCV(
        estimator=pipeline,
        param_grid={
            "ridge__alpha": ALPHAS
        },
        scoring="r2",
        cv=cv,
        n_jobs=-1
    )

    search.fit(X_train, y_train)

    best_model = search.best_estimator_

    # Predictions on unseen test data
    predictions = best_model.predict(X_test)

    r2 = r2_score(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    print(f"\n{name} RIDGE REGRESSION")
    print("=" * 45)

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))
    print("Best alpha:", search.best_params_["ridge__alpha"])
    print(f"Best cross-validation R2: {search.best_score_:.4f}")

    print(f"Test R2: {r2:.4f}")
    print(f"Test RMSE: {rmse:.4f} percentage points")
    print(f"Test MAE: {mae:.4f} percentage points")

    # Save model
    joblib.dump(
        best_model,
        f"results/models/{name.lower()}_ridge.pkl"
    )

    return {
        "model": name,
        "best_alpha": search.best_params_["ridge__alpha"],
        "cv_r2": search.best_score_,
        "test_r2": r2,
        "test_rmse": rmse,
        "test_mae": mae
    }


# --------------------------------------------------
# 3. Load datasets
# --------------------------------------------------

single = pd.read_csv(
    "data/processed/single_layer_dataset.csv"
)

two = pd.read_csv(
    "data/processed/two_layer_dataset.csv"
)


# --------------------------------------------------
# 4. Train single-layer Ridge model
# --------------------------------------------------

single_results = train_model(
    df=single,
    categorical_features=["material"],
    numerical_features=["thickness_nm"],
    name="Single Layer"
)


# --------------------------------------------------
# 5. Train two-layer Ridge model
# --------------------------------------------------

two_results = train_model(
    df=two,
    categorical_features=[
        "outer_material",
        "inner_material"
    ],
    numerical_features=[
        "outer_thickness_nm",
        "inner_thickness_nm"
    ],
    name="Two Layer"
)


# --------------------------------------------------
# 6. Save comparison
# --------------------------------------------------

results = pd.DataFrame([
    single_results,
    two_results
])

results.to_csv(
    "results/ridge_model_metrics.csv",
    index=False
)

print("\nRIDGE REGRESSION SUMMARY")
print("=" * 45)
print(results.to_string(index=False))

print("\nModels saved in results/models/")
print("Metrics saved in results/ridge_model_metrics.csv")
