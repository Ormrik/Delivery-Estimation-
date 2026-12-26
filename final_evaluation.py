from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


RANDOM_STATE = 42
DATA_PATH = Path(__file__).resolve().parent / "dubai_food_delivery_time.csv"
MODEL_PATH = Path(__file__).resolve().parent / "best_delivery_time_model.joblib"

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


def load_and_clean_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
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
        {"dubai marina": "Dubai Marina", "Downtown": "Downtown Dubai"}
    )
    df["traffic_level"] = df["traffic_level"].replace(
        {"Med": "Medium", "high": "High"}
    )
    df["food_type"] = df["food_type"].replace({"Burger": "Burgers"})
    df["vehicle_type"] = df["vehicle_type"].replace({"Bike": "Bicycle"})
    return df


def make_pipeline() -> Pipeline:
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
    preprocessor = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )
    model = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.08,
        max_depth=3,
        min_samples_leaf=40,
        max_leaf_nodes=63,
        l2_regularization=5.0,
        early_stopping=True,
        random_state=RANDOM_STATE,
    )
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def predict_delivery_time(
    area: str,
    food_type: str,
    time_of_day: str,
    distance_km: float,
    items_in_order: float,
    traffic_level: str,
    weather: str,
    vehicle_type: str,
) -> float:
    model = joblib.load(MODEL_PATH)
    input_frame = pd.DataFrame(
        [
            {
                "area": area,
                "food_type": food_type,
                "time_of_day": time_of_day,
                "distance_km": distance_km,
                "items_in_order": items_in_order,
                "traffic_level": traffic_level,
                "weather": weather,
                "vehicle_type": vehicle_type,
            }
        ],
        columns=FEATURES,
    )
    return float(model.predict(input_frame)[0])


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

    pipeline = make_pipeline()
    pipeline.fit(X_train, y_train)

    # This is the only test-set evaluation.
    y_test_values = y_test.to_numpy(dtype=float)
    predictions = np.asarray(pipeline.predict(X_test), dtype=float)
    rmse = float(np.sqrt(mean_squared_error(y_test_values, predictions)))
    mae = float(mean_absolute_error(y_test_values, predictions))
    r2 = float(r2_score(y_test_values, predictions))

    joblib.dump(pipeline, MODEL_PATH)

    # Plot actual against predicted.
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_test_values, predictions, alpha=0.35, s=18)
    limits = [
        min(float(np.min(y_test_values)), float(np.min(predictions))),
        max(float(np.max(y_test_values)), float(np.max(predictions))),
    ]
    ax.plot(limits, limits, color="red", linestyle="--", label="Perfect prediction")
    ax.set_xlabel("Actual delivery time (minutes)")
    ax.set_ylabel("Predicted delivery time (minutes)")
    ax.set_title("Actual vs Predicted Delivery Time")
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        Path(__file__).resolve().parent / "actual_vs_predicted.png",
        dpi=150,
    )
    plt.close(fig)

    residuals = y_test.to_numpy() - predictions

    # Plot the residual distribution.
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(residuals, bins=40, edgecolor="black", alpha=0.75)
    ax.axvline(0, color="red", linestyle="--", label="Zero residual")
    ax.set_xlabel("Residual: actual - predicted (minutes)")
    ax.set_ylabel("Frequency")
    ax.set_title("Residual Distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        Path(__file__).resolve().parent / "residual_distribution.png",
        dpi=150,
    )
    plt.close(fig)

    evaluation = X_test.copy()
    evaluation["actual"] = y_test
    evaluation["predicted"] = predictions
    evaluation["residual"] = residuals
    evaluation["absolute_error"] = np.abs(residuals)

    largest_errors = evaluation.sort_values(
        "absolute_error", ascending=False
    ).head(20)
    largest_errors.to_csv(
        Path(__file__).resolve().parent / "largest_prediction_errors.csv",
        index=False,
    )

    group_rows = []
    for column in ["traffic_level", "weather", "vehicle_type"]:
        for group, subset in evaluation.groupby(column, dropna=False):
            if len(subset) == 0:
                continue
            group_rows.append(
                {
                    "Group type": column,
                    "Group": "Missing" if pd.isna(group) else str(group),
                    "Rows": len(subset),
                    "RMSE": float(
                        np.sqrt(
                            mean_squared_error(
                                subset["actual"], subset["predicted"]
                            )
                        )
                    ),
                    "MAE": float(
                        mean_absolute_error(
                            subset["actual"], subset["predicted"]
                        )
                    ),
                }
            )
    group_analysis = pd.DataFrame(group_rows).sort_values(
        ["Group type", "RMSE"], ascending=[True, False]
    )
    group_analysis.to_csv(
        Path(__file__).resolve().parent / "test_performance_by_group.csv",
        index=False,
        float_format="%.4f",
    )

    print("Previous cross-validation comparison:")
    print(
        pd.DataFrame(
            [
                ("Gradient Boosting", 6.7754),
                ("HistGradientBoosting", 6.7737),
                ("Random Forest", 7.0926),
            ],
            columns=["Model", "Optimised CV RMSE"],
        )
        .sort_values("Optimised CV RMSE")
        .to_string(index=False)
    )
    print("\nSelected model: HistGradientBoosting")
    print(f"Final test RMSE: {rmse:.4f}")
    print(f"Final test MAE: {mae:.4f}")
    print(f"Final test R2: {r2:.4f}")
    print(f"Saved model: {MODEL_PATH}")

    print("\nLargest absolute errors:")
    print(
        largest_errors[
            [
                "actual",
                "predicted",
                "residual",
                "absolute_error",
                "distance_km",
                "items_in_order",
                "traffic_level",
                "weather",
                "vehicle_type",
            ]
        ].head(10).to_string(index=False)
    )

    print("\nTest performance by category:")
    print(group_analysis.to_string(index=False))

    example = predict_delivery_time(
        area="Dubai Marina",
        food_type="Pizza",
        time_of_day="Evening",
        distance_km=5.0,
        items_in_order=3,
        traffic_level="Medium",
        weather="Clear",
        vehicle_type="Motorbike",
    )
    print(f"\nExample prediction: {example:.2f} minutes")


if __name__ == "__main__":
    main()
