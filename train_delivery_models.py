from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.model_selection import RandomizedSearchCV, KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_STATE = 42
DATA_PATH = Path(__file__).resolve().parent / "dubai_food_delivery_time.csv"

TARGET = "delivery_time_min"
NUMERIC_FEATURES = ["distance_km", "items_in_order"]
CATEGORICAL_FEATURES = [
    "area",
    "food_type",
    "time_of_day",
    "traffic_level",
    "weather",
    "vehicle_type",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

ENGINEERED_FEATURES = [
    "distance_per_item",
    "traffic_weather",
    "distance_traffic",
    "distance_vehicle",
    "time_traffic",
    "food_order_size",
]


def load_and_clean_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    expected_columns = set(FEATURES + [TARGET, "order_id"])
    missing_columns = expected_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    # Fixed, domain-based cleaning rules. These rules do not use train/test statistics.
    df = df.drop_duplicates()
    df = df[
        df[TARGET].notna()
        & (df[TARGET] > 0)
        & (df[TARGET] <= 180)
    ].copy()
    df = df[
        df["distance_km"].isna()
        | ((df["distance_km"] > 0) & (df["distance_km"] <= 100))
    ].copy()
    df = df[
        df["items_in_order"].isna()
        | ((df["items_in_order"] >= 1) & (df["items_in_order"] <= 9))
    ].copy()

    df["area"] = df["area"].replace(
        {
            "dubai marina": "Dubai Marina",
            "Downtown": "Downtown Dubai",
        }
    )
    df["traffic_level"] = df["traffic_level"].replace(
        {"Med": "Medium", "high": "High"}
    )
    df["food_type"] = df["food_type"].replace({"Burger": "Burgers"})
    df["vehicle_type"] = df["vehicle_type"].replace({"Bike": "Bicycle"})

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    engineered = df.copy()

    engineered["distance_per_item"] = (
        engineered["distance_km"] / engineered["items_in_order"]
    )
    engineered["traffic_weather"] = (
        engineered["traffic_level"].fillna("Missing").astype(str)
        + "_"
        + engineered["weather"].fillna("Missing").astype(str)
    )
    engineered["distance_traffic"] = (
        engineered["traffic_level"].fillna("Missing").astype(str)
        + "_"
        + pd.cut(
            engineered["distance_km"],
            bins=[-np.inf, 3, 6, 10, np.inf],
            labels=["short", "medium", "long", "very_long"],
        ).astype(str)
    )
    engineered["distance_vehicle"] = (
        engineered["vehicle_type"].fillna("Missing").astype(str)
        + "_"
        + pd.cut(
            engineered["distance_km"],
            bins=[-np.inf, 3, 6, 10, np.inf],
            labels=["short", "medium", "long", "very_long"],
        ).astype(str)
    )
    engineered["time_traffic"] = (
        engineered["time_of_day"].fillna("Missing").astype(str)
        + "_"
        + engineered["traffic_level"].fillna("Missing").astype(str)
    )
    engineered["food_order_size"] = (
        engineered["food_type"].fillna("Missing").astype(str)
        + "_"
        + pd.cut(
            engineered["items_in_order"],
            bins=[-np.inf, 1, 3, 9, np.inf],
            labels=["small", "medium", "large", "extra_large"],
        ).astype(str)
    )

    engineered["distance_per_item"] = engineered[
        "distance_per_item"
    ].replace([np.inf, -np.inf], np.nan)
    return engineered


def make_preprocessor(*, scale_numeric: bool) -> ColumnTransformer:
    numeric_steps: list[Any] = [
        ("imputer", SimpleImputer(strategy="median"))
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(numeric_steps)
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def make_feature_preprocessor(
    numerical_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numerical_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )


def build_models() -> dict[str, Pipeline]:
    models: dict[str, Pipeline] = {
        "Linear Regression": Pipeline(
            [
                ("preprocessor", make_preprocessor(scale_numeric=True)),
                ("model", LinearRegression()),
            ]
        ),
        "Random Forest Regressor": Pipeline(
            [
                ("preprocessor", make_preprocessor(scale_numeric=False)),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=300,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Extra Trees Regressor": Pipeline(
            [
                ("preprocessor", make_preprocessor(scale_numeric=False)),
                (
                    "model",
                    ExtraTreesRegressor(
                        n_estimators=300,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Gradient Boosting Regressor": Pipeline(
            [
                ("preprocessor", make_preprocessor(scale_numeric=False)),
                (
                    "model",
                    GradientBoostingRegressor(
                        n_estimators=200,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting Regressor": Pipeline(
            [
                ("preprocessor", make_preprocessor(scale_numeric=False)),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=200,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }

    if importlib.util.find_spec("xgboost") is not None:
        from xgboost import XGBRegressor  # pyright: ignore[reportMissingImports]

        models["XGBoost"] = Pipeline(
            [
                ("preprocessor", make_preprocessor(scale_numeric=False)),
                (
                    "model",
                    XGBRegressor(
                        n_estimators=300,
                        learning_rate=0.05,
                        max_depth=6,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                        objective="reg:squarederror",
                    ),
                ),
            ]
        )

    if importlib.util.find_spec("catboost") is not None:
        from catboost import CatBoostRegressor  # pyright: ignore[reportMissingImports]

        models["CatBoost"] = Pipeline(
            [
                ("preprocessor", make_preprocessor(scale_numeric=False)),
                (
                    "model",
                    CatBoostRegressor(
                        iterations=300,
                        learning_rate=0.05,
                        depth=6,
                        loss_function="RMSE",
                        random_seed=RANDOM_STATE,
                        verbose=False,
                    ),
                ),
            ]
        )

    return models


def evaluate_engineered_features(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    engineered = engineer_features(X_train)
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = "neg_root_mean_squared_error"

    base_numerical = ["distance_km", "items_in_order"]
    base_categorical = CATEGORICAL_FEATURES

    models = {
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=3,
            min_samples_leaf=10,
            min_samples_split=2,
            subsample=0.7,
            loss="squared_error",
            random_state=RANDOM_STATE,
            n_iter_no_change=15,
            validation_fraction=0.1,
            tol=1e-5,
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.08,
            max_depth=3,
            min_samples_leaf=40,
            max_leaf_nodes=63,
            l2_regularization=5.0,
            early_stopping=True,
            random_state=RANDOM_STATE,
        ),
    }

    candidate_categories = {
        "traffic_weather": ["traffic_weather"],
        "distance_traffic": ["distance_traffic"],
        "distance_vehicle": ["distance_vehicle"],
        "time_traffic": ["time_traffic"],
        "food_order_size": ["food_order_size"],
    }
    candidate_numerical = {
        "distance_per_item": ["distance_per_item"],
    }

    def rmse_scores(
        model,
        numerical_features: list[str],
        categorical_features: list[str],
    ) -> np.ndarray:
        pipeline = Pipeline(
            [
                (
                    "preprocessor",
                    make_feature_preprocessor(
                        numerical_features,
                        categorical_features,
                    ),
                ),
                ("model", model),
            ]
        )
        scores = cross_val_score(
            pipeline,
            engineered,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
        )
        return -scores

    rows: list[dict[str, object]] = []
    retained_numerical: list[str] = []
    retained_categorical: list[str] = []

    for model_name, model in models.items():
        baseline_scores = rmse_scores(
            model,
            base_numerical,
            base_categorical,
        )
        baseline_rmse = float(np.mean(baseline_scores))

        for feature_name in ENGINEERED_FEATURES:
            extra_numerical = (
                candidate_numerical.get(feature_name, [])
            )
            extra_categorical = (
                candidate_categories.get(feature_name, [])
            )
            candidate_scores = rmse_scores(
                model,
                base_numerical + extra_numerical,
                base_categorical + extra_categorical,
            )
            improvements = baseline_scores - candidate_scores
            rows.append(
                {
                    "Model": model_name,
                    "Feature": feature_name,
                    "Baseline CV RMSE": baseline_rmse,
                    "Candidate CV RMSE": float(np.mean(candidate_scores)),
                    "Mean improvement": float(np.mean(improvements)),
                    "Folds improved": int(np.sum(improvements > 0)),
                    "Retain": bool(
                        np.mean(improvements) > 0.01
                        and np.sum(improvements > 0) >= 4
                    ),
                }
            )

        selected_numerical = base_numerical.copy()
        selected_categorical = base_categorical.copy()
        selected_scores = baseline_scores
        selected_features: list[str] = []

        for feature_name in ENGINEERED_FEATURES:
            extra_numerical = candidate_numerical.get(feature_name, [])
            extra_categorical = candidate_categories.get(feature_name, [])
            candidate_scores = rmse_scores(
                model,
                selected_numerical + extra_numerical,
                selected_categorical + extra_categorical,
            )
            improvement = float(np.mean(selected_scores - candidate_scores))
            folds_improved = int(
                np.sum(selected_scores - candidate_scores > 0)
            )
            if improvement > 0.01 and folds_improved >= 4:
                selected_numerical += extra_numerical
                selected_categorical += extra_categorical
                selected_scores = candidate_scores
                selected_features.append(feature_name)

        combined_scores = rmse_scores(
            model,
            selected_numerical,
            selected_categorical,
        )
        rows.append(
            {
                "Model": model_name,
                "Feature": "Forward-selected combination",
                "Baseline CV RMSE": baseline_rmse,
                "Candidate CV RMSE": float(np.mean(combined_scores)),
                "Mean improvement": float(
                    np.mean(baseline_scores - combined_scores)
                ),
                "Folds improved": int(
                    np.sum(baseline_scores - combined_scores > 0)
                ),
                "Retain": bool(selected_features),
            }
        )

        if model_name == "Gradient Boosting":
            retained_numerical = selected_numerical
            retained_categorical = selected_categorical

    return pd.DataFrame(rows), retained_numerical, retained_categorical


def tune_best_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> list[dict[str, object]]:
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = "neg_root_mean_squared_error"

    tuning_specs = {
        "Gradient Boosting Regressor": (
            Pipeline(
                [
                    ("preprocessor", make_preprocessor(scale_numeric=False)),
                    (
                        "model",
                        GradientBoostingRegressor(
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            {
                "model__n_estimators": [100, 150, 200, 300, 400],
                "model__learning_rate": [0.01, 0.03, 0.05, 0.08, 0.1],
                "model__max_depth": [2, 3, 4, 5],
                "model__min_samples_leaf": [1, 3, 5, 10, 15],
                "model__min_samples_split": [2, 5, 10, 20],
                "model__subsample": [0.7, 0.8, 0.9, 1.0],
                "model__max_features": [None, "sqrt", 0.7, 0.9],
                "model__loss": ["huber", "squared_error"],
                "model__n_iter_no_change": [10, 15],
                "model__validation_fraction": [0.1, 0.15],
                "model__tol": [1e-4, 1e-5],
            },
        ),
        "HistGradientBoosting Regressor": (
            Pipeline(
                [
                    ("preprocessor", make_preprocessor(scale_numeric=False)),
                    (
                        "model",
                        HistGradientBoostingRegressor(
                            random_state=RANDOM_STATE,
                            early_stopping=True,
                        ),
                    ),
                ]
            ),
            {
                "model__learning_rate": [0.03, 0.05, 0.08, 0.1],
                "model__max_iter": [150, 200, 300, 400],
                "model__max_depth": [2, 3, 4, 5, None],
                "model__min_samples_leaf": [10, 15, 20, 30, 40],
                "model__l2_regularization": [0, 0.1, 1.0, 5.0, 10.0],
                "model__max_leaf_nodes": [15, 31, 63, 127],
            },
        ),
        "Random Forest Regressor": (
            Pipeline(
                [
                    ("preprocessor", make_preprocessor(scale_numeric=False)),
                    (
                        "model",
                        RandomForestRegressor(
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            {
                "model__n_estimators": [200, 300, 400, 500],
                "model__max_depth": [None, 8, 12, 16, 24],
                "model__min_samples_leaf": [1, 2, 4, 6, 10],
                "model__min_samples_split": [2, 5, 10],
                "model__max_features": [None, "sqrt", 0.7, 1.0],
                "model__bootstrap": [True, False],
            },
        ),
    }

    tuning_results: list[dict[str, object]] = []
    for name, (pipeline, parameter_grid) in tuning_specs.items():
        original_scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
        )
        original_rmse = -float(np.mean(original_scores))

        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=parameter_grid,
            n_iter=18,
            scoring=scoring,
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            refit=True,
            error_score="raise",
        )
        search.fit(X_train, y_train)

        optimised_rmse = -float(search.best_score_)
        tuning_results.append(
            {
                "Model": name,
                "Original validation RMSE": original_rmse,
                "Optimised validation RMSE": optimised_rmse,
                "Improvement RMSE": original_rmse - optimised_rmse,
                "Best hyperparameters": search.best_params_,
                "Best estimator": search.best_estimator_,
            }
        )

    return tuning_results


def main() -> None:
    df = load_and_clean_data(DATA_PATH)
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )

    results: list[dict[str, float | str]] = []
    original_test_rmse: dict[str, float] = {}
    for name, pipeline in build_models().items():
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
        mae = float(mean_absolute_error(y_test, predictions))
        r2 = float(r2_score(y_test, predictions))
        if name in {
            "Gradient Boosting Regressor",
            "HistGradientBoosting Regressor",
            "Random Forest Regressor",
        }:
            original_test_rmse[name] = rmse
        results.append(
            {
                "Model": name,
                "RMSE": rmse,
                "MAE": mae,
                "R2": r2,
            }
        )

    comparison = (
        pd.DataFrame(results)
        .sort_values("RMSE", ascending=True)
        .reset_index(drop=True)
    )
    print(f"\nCleaned rows: {len(df):,}")
    print(f"Training rows: {len(X_train):,}")
    print(f"Test rows: {len(X_test):,}")
    print("\nModel comparison (sorted by lowest RMSE):")
    print(comparison.to_string(index=False, formatters={
        "RMSE": lambda value: f"{value:.4f}",
        "MAE": lambda value: f"{value:.4f}",
        "R2": lambda value: f"{value:.4f}",
    }))

    comparison.to_csv(
        DATA_PATH.parent / "model_comparison.csv",
        index=False,
        float_format="%.6f",
    )

    print("\nRandomized hyperparameter tuning (5-fold CV on training partition only):")
    tuning_results = tune_best_models(X_train, y_train)

    tuning_table_rows: list[dict[str, object]] = []
    for result in tuning_results:
        name = str(result["Model"])
        best_estimator = cast(Pipeline, result["Best estimator"])
        test_predictions = best_estimator.predict(X_test)
        final_test_rmse = float(
            np.sqrt(mean_squared_error(y_test, test_predictions))
        )
        tuning_table_rows.append(
            {
                "Model": name,
                "Original RMSE": original_test_rmse[name],
                "Original validation RMSE": result["Original validation RMSE"],
                "Optimised validation RMSE": result["Optimised validation RMSE"],
                "RMSE improvement": result["Improvement RMSE"],
                "Optimised final test RMSE": final_test_rmse,
                "Best hyperparameters": result["Best hyperparameters"],
            }
        )

    tuning_table = (
        pd.DataFrame(tuning_table_rows)
        .sort_values("Optimised validation RMSE", ascending=True)
        .reset_index(drop=True)
    )
    print(
        tuning_table[
            [
                "Model",
                "Original RMSE",
                "Original validation RMSE",
                "Optimised validation RMSE",
                "RMSE improvement",
                "Optimised final test RMSE",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nBest hyperparameters:")
    for row in tuning_table.to_dict("records"):
        print(f"{row['Model']}: {row['Best hyperparameters']}")

    tuning_export = tuning_table[
        [
            "Model",
            "Original RMSE",
            "Original validation RMSE",
            "Optimised validation RMSE",
            "RMSE improvement",
            "Optimised final test RMSE",
            "Best hyperparameters",
        ]
    ].copy()
    tuning_export["Best hyperparameters"] = tuning_export[
        "Best hyperparameters"
    ].astype(str)
    tuning_export.to_csv(
        DATA_PATH.parent / "optimised_model_comparison.csv",
        index=False,
        float_format="%.6f",
    )

    print("\nFeature-engineering cross-validation (training partition only):")
    feature_results, _, _ = evaluate_engineered_features(X_train, y_train)
    print(
        feature_results.to_string(
            index=False,
            formatters={
                "Baseline CV RMSE": lambda value: f"{value:.4f}",
                "Candidate CV RMSE": lambda value: f"{value:.4f}",
                "Mean improvement": lambda value: f"{value:.4f}",
            },
        )
    )
    feature_results.to_csv(
        DATA_PATH.parent / "feature_engineering_cv.csv",
        index=False,
        float_format="%.6f",
    )


if __name__ == "__main__":
    main()
