from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_delivery_time_model.joblib"

FEATURE_COLUMNS = [
    "area",
    "food_type",
    "time_of_day",
    "distance_km",
    "items_in_order",
    "traffic_level",
    "weather",
    "vehicle_type",
]


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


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
    model = load_model()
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
        columns=FEATURE_COLUMNS,
    )
    return float(model.predict(input_frame)[0])


st.set_page_config(
    page_title="Delivery Time Estimator",
    page_icon=":delivery_truck:",
    layout="wide",
)

st.title("Food Delivery Time Estimator")
st.write(
    "Estimate delivery time using the final HistGradientBoosting "
    "model selected from cross-validation."
)

left, right = st.columns([2, 1])

with left:
    col1, col2 = st.columns(2)
    with col1:
        area = st.selectbox(
            "Area",
            [
                "Al Barsha",
                "Business Bay",
                "Deira",
                "Downtown Dubai",
                "Dubai Marina",
                "Dubai Silicon Oasis",
                "Jumeirah",
                "Jumeirah Village Circle",
            ],
        )
        food_type = st.selectbox(
            "Food type",
            [
                "Burgers",
                "Desserts",
                "Fried chicken",
                "Grills",
                "Pizza",
                "Salads",
                "Sandwiches",
                "Seafood",
            ],
        )
        time_of_day = st.selectbox(
            "Time of day",
            ["Morning", "Afternoon", "Lunch", "Evening", "Late night"],
        )
        distance_km = st.number_input(
            "Distance (km)",
            min_value=0.1,
            max_value=100.0,
            value=5.0,
            step=0.1,
        )

    with col2:
        items_in_order = st.number_input(
            "Items in order",
            min_value=1,
            max_value=9,
            value=3,
            step=1,
        )
        traffic_level = st.selectbox(
            "Traffic level",
            ["Low", "Medium", "High"],
        )
        weather = st.selectbox(
            "Weather",
            ["Clear", "Extreme heat", "Sandstorm", "Rain", "Fog"],
        )
        vehicle_type = st.selectbox(
            "Vehicle type",
            ["Motorbike", "Car", "Bicycle", "Motorcycle"],
        )

    if st.button("Predict delivery time", type="primary", use_container_width=True):
        prediction = predict_delivery_time(
            area=area,
            food_type=food_type,
            time_of_day=time_of_day,
            distance_km=float(distance_km),
            items_in_order=float(items_in_order),
            traffic_level=traffic_level,
            weather=weather,
            vehicle_type=vehicle_type,
        )

        st.success(f"Estimated delivery time: {prediction:.1f} minutes")
        st.caption(
            f"Approximate range: {max(0.0, prediction - 6.64):.1f} to "
            f"{prediction + 6.64:.1f} minutes"
        )

with right:
    st.subheader("Held-out test performance")
    st.metric("RMSE", "6.6376 minutes")
    st.metric("MAE", "4.6778 minutes")
    st.metric("R-squared", "0.6838")
    st.caption(
        "These metrics are from the untouched 20% test set and describe "
        "overall performance, not a guarantee for every individual order."
    )
